// SPDX-FileCopyrightText: 2026 Infernux contributors
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include "InxPhyGpuContactReadback.h"

#include "../PhysicsDeviceBufferRange.h"
#include "../PhysicsFixedInputs.h"
#include "../PhysicsGpuJointMotion.h"
#include "../PhysicsGpuPoseSource.h"
#include "../PhysicsParticipantStage.h"
#include "InxPhyGpuModel.h"

#include <deque>
#include <function/renderer/rhi/RhiComputeKernel.h>
#include <functional>
#include <optional>
#include <unordered_map>
#include <variant>

namespace infernux
{
enum class ForceMode;
}

namespace infernux::physics::inxphygpu
{

class InxPhyGpuStep;
struct InxPhyGpuCollisionModel;
namespace detail
{
struct LazyPublishedRayState;
}

enum class ConstraintTapeBuffer : uint8_t
{
    Settings,
    Counts,
    Rows,
    Columns,
    RowStates,
    Contacts,
    Mass,
    MassTopology,
    TransposeOffsets,
    TransposeEntries,
    Count
};

template <class T> using ConstraintTapeBuffers = std::array<T, static_cast<size_t>(ConstraintTapeBuffer::Count)>;

struct InxPhyGpuConstraintTape
{
    uint32_t worlds, dofs, rowCapacity, columnCapacity;
    std::vector<ConstraintTapeBuffers<std::shared_ptr<rhi::ComputeBuffer>>> substeps;
};

struct InxPhyGpuCollisionCapacity
{
    uint32_t candidatesPerWorld = 0;
    uint32_t contactsPerWorld = 0;
    uint32_t ccdImpactScale = 1;

    static uint32_t SceneImpactCapacity(const InxPhyGpuModel &model, uint32_t scale);
};

struct InxPhyGpuContactSolver
{
    static constexpr uint32_t IterationCount = 4;

    uint32_t rowsPerWorld = 0;
    uint32_t columnsPerWorld = 0;
    float minimumRestitutionSpeed = 2.0f;
    float linearCastThreshold = 0.5f;
    float penetrationSlop = 0.002f; // Penetration tolerated by position recovery, in metres.
    // Deepest penetration (m) that feeds the contact recovery cap.
    float maxPenetrationRecovery = 0.05f;
    // Maximum static depenetration velocity (m/s, Unity 6.7 defaultMaxDepenetrationVelocity = 10.0).
    float maxDepenetrationVelocity = 10.0f;
    // Scoped to one rejected Fixed tick after exact CCD retries have failed.
    bool conservativeCcd = false;
};

struct InxPhyGpuSleepSettings
{
    float quietTime = 0.5f;       // Seconds of continuous quiet required.
    float pointVelocity = 0.005f; // Maximum speed in m/s at a shape point.
};

struct InxPhyGpuContactStream
{
    // Counts retain the requested sizes even when a stream runs out of capacity.
    std::shared_ptr<rhi::ComputeBuffer> candidateCounts;
    std::shared_ptr<rhi::ComputeBuffer> contactCounts;
    std::shared_ptr<rhi::ComputeBuffer> records;
    std::shared_ptr<rhi::ComputeBuffer> stepStatus;
    std::shared_ptr<rhi::ComputeBuffer> topology;
    std::shared_ptr<rhi::ComputeBuffer> narrowphaseStatus;
};

struct InxPhyGpuContactReport
{
    ModelVector pointSeparation, normal, relativeVelocity, impulse;
    ModelWords endpoints, identity;
};

enum InxPhyGpuRayFlags : uint32_t
{
    InxPhyGpuRayIncludeStatic = 1,
    InxPhyGpuRayIncludeTriggers = 2,
    InxPhyGpuRayHitBackFaces = 4,
    InxPhyGpuRayTargetGeometry = 8,
};

struct InxPhyGpuRay
{
    ModelVector originLimit{}; // xyz origin and maximum distance.
    ModelVector direction{};   // Unit direction in xyz.
    ModelWords filter{UINT32_MAX, NoModelIndex, InxPhyGpuRayIncludeStatic | InxPhyGpuRayIncludeTriggers, 0};
};

struct InxPhyGpuRayHit
{
    ModelVector normalDistance; // World normal and distance (-1 for a miss).
    ModelWords identity;        // Geometry row, body row, subshape ID, asset face index.
};

struct InxPhyGpuRayBatchLayout
{
    uint32_t raysPerWorld = 0;
    bool sharedRays = false; // One input row broadcast to every world.
};

struct InxPhyGpuRayBuffers
{
    std::shared_ptr<rhi::ComputeBuffer> inputs;
    std::shared_ptr<rhi::ComputeBuffer> hits;
};

struct InxPhyGpuPreparedRayBatch
{
    std::shared_ptr<rhi::PreparedComputeBatch> packet;
    std::shared_ptr<rhi::ComputeBuffer> hits;
    uint32_t count = 0;
    // Keep the geometry reserved while this query can still enter the queue.
    std::array<std::shared_ptr<rhi::ComputeBuffer>, 2> geometry;
};

struct InxPhyGpuPreparedBodyBounds
{
    std::shared_ptr<rhi::PreparedComputeBatch> packet;
    std::shared_ptr<const std::vector<uint32_t>> rows;

    [[nodiscard]] std::vector<uint32_t> ReadMatchingRows() const;
};

[[nodiscard]] std::vector<uint32_t> ReadInxPhyGpuSelection(const rhi::PreparedComputeBatch &packet, uint32_t count);

enum InxPhyGpuGeometryType : uint32_t;

struct InxPhyGpuQueryVolume
{
    ModelPose pose;
    ModelVector size{};
    InxPhyGpuGeometryType type;
    uint32_t layers;
    bool triggers;
};

struct InxPhyGpuShapeCastHit
{
    InxPhyGpuRayHit surface;
    ModelVector point; // World witness on the target, with numerical status in w.
};

struct InxPhyGpuDeviceRays
{
    PhysicsDeviceBufferRange origins, directions;
    uint32_t count;
    float maxDistance;
    ModelWords filter{UINT32_MAX, NoModelIndex, InxPhyGpuRayIncludeStatic | InxPhyGpuRayIncludeTriggers, 0};
};

struct InxPhyGpuParticleGeometry;

class InxPhyGpuPairQuery final
{
  public:
    InxPhyGpuPairQuery(rhi::ComputeHost &host, ShaderCodeTarget target);
    [[nodiscard]] std::shared_ptr<rhi::PreparedComputeBatch> Prepare(rhi::ComputeHost &host,
                                                                     const std::vector<ModelWords> &data);

  private:
    rhi::ComputeDispatchDesc m_dispatch;
};

/// Queries consume an accepted pose buffer and their immutable geometry.
class InxPhyGpuPublishedRayQuery
{
  public:
    [[nodiscard]] InxPhyGpuPreparedRayBatch
    Prepare(rhi::ComputeHost &host, const PhysicsGpuPoseSource &source, uint32_t rayCount, bool readback,
            std::vector<rhi::ComputeBufferUpdate> updates, const InxPhyGpuDeviceRays *deviceRays = nullptr,
            const PhysicsDeviceRayOutputs *outputs = nullptr, uint32_t allHitCapacity = 0,
            const std::vector<InxPhyGpuRay> *hostRays = nullptr) const;
    [[nodiscard]] InxPhyGpuPreparedBodyBounds PrepareBodyBounds(rhi::ComputeHost &host,
                                                                const PhysicsGpuPoseSource &source,
                                                                const ModelVector &minimum, const ModelVector &maximum,
                                                                uint32_t layers, bool triggers,
                                                                std::vector<rhi::ComputeBufferUpdate> updates) const;
    [[nodiscard]] std::shared_ptr<rhi::PreparedComputeBatch>
    PrepareClosestPoint(rhi::ComputeHost &host, const PhysicsGpuPoseSource &source, const ModelVector &point,
                        uint32_t first, uint32_t end, bool closedMesh,
                        std::vector<rhi::ComputeBufferUpdate> updates) const;
    [[nodiscard]] std::shared_ptr<rhi::PreparedComputeBatch>
    PrepareOverlap(rhi::ComputeHost &host, const PhysicsGpuPoseSource &source, const InxPhyGpuQueryVolume &query,
                   std::vector<rhi::ComputeBufferUpdate> updates) const;
    [[nodiscard]] std::shared_ptr<rhi::PreparedComputeBatch>
    PrepareShapeCast(rhi::ComputeHost &host, ShaderCodeTarget target, const PhysicsGpuPoseSource &source,
                     const InxPhyGpuQueryVolume &volume, const ModelVector &direction, float maximum,
                     const std::vector<ModelWords> &exclusions, const std::function<uint32_t(uint32_t)> &bodyId,
                     std::vector<rhi::ComputeBufferUpdate> updates) const;
    [[nodiscard]] const std::shared_ptr<rhi::ComputeBuffer> &Inputs() const noexcept
    {
        return m_inputs;
    }
    [[nodiscard]] uint32_t Capacity() const noexcept
    {
        return m_capacity;
    }
    [[nodiscard]] InxPhyGpuParticleGeometry ParticleGeometry() const;

  private:
    friend class InxPhyGpuStep;
    void EnsureRayWork(rhi::ComputeHost &host, std::vector<rhi::ComputeBufferUpdate> &updates) const;
    void AppendGeometry(std::vector<rhi::ComputeDispatchDesc> &dispatches, const PhysicsGpuPoseSource &source) const;
    mutable std::shared_ptr<rhi::ComputeBuffer> m_inputs;
    std::shared_ptr<rhi::ComputeBuffer> m_settings;
    mutable std::shared_ptr<rhi::ComputeBuffer> m_inputSettings, m_outputSettings;
    std::shared_ptr<rhi::ComputeBuffer> m_boundsRequest, m_boundsMask, m_closestRequest, m_closestResult;
    std::shared_ptr<rhi::ComputeBuffer> m_overlapRequest, m_overlapMask;
    std::shared_ptr<rhi::ComputeBuffer> m_particlePoses, m_particleShapes, m_particleCold;
    rhi::ComputeDispatchDesc m_geometry;
    mutable rhi::ComputeDispatchDesc m_pack, m_project, m_traceAll;
    rhi::ComputeDispatchDesc m_selectBounds, m_closest, m_overlap;
    mutable rhi::ComputeDispatchDesc m_shapeCast;
    mutable std::unordered_map<uint64_t, std::shared_ptr<rhi::ComputeBuffer>> m_shapeCastRequests;
    mutable std::vector<rhi::ComputeDispatchDesc> m_rayWork;
    mutable std::shared_ptr<detail::LazyPublishedRayState> m_lazyRays;
    mutable std::shared_ptr<rhi::ComputeBuffer> m_inputScratch, m_output;
    struct RayGeometry
    {
        std::weak_ptr<rhi::ComputeBuffer> poses;
        rhi::SubmissionTicket poseWrite, framesBeforeProjection;
        std::shared_ptr<rhi::ComputeBuffer> frames, bounds;
    };
    mutable std::unordered_map<uint64_t, RayGeometry> m_rayGeometry;
    uint32_t m_geometryCount = 0, m_bodyCount = 0, m_capacity = 0;
    std::shared_ptr<const std::vector<uint32_t>> m_bodyBoundsRows;
};

enum class InxPhyGpuBodyCommandKind : uint32_t
{
    SetPosition,
    SetRotation,
    SetLinearVelocity,
    SetAngularVelocity,
    Force,
    Torque,
    ForceAtPosition,
    MovePosition,
    MoveRotation,
    ResetMotion,
    Sleep,
    Wake,
    ApplyPendingWrench,
    SetGravityFactor,
};

enum class InxPhyGpuPoseCommandFlags : uint32_t
{
    None,
    PreserveDrive,
    TemporaryStatic,
};

struct InxPhyGpuFixedInputUpdate
{
    uint32_t world;
    PhysicsFixedInputs value;
    bool durationChanged, gravityChanged;
};

struct InxPhyGpuBodyCommand
{
    uint32_t world;
    uint32_t body;
    InxPhyGpuBodyCommandKind kind;
    union {
        ForceMode mode{};
        InxPhyGpuPoseCommandFlags poseFlags;
    };
    ModelVector value{}; // World xyz, or wxyz for rotations.
    ModelVector point{}; // Application point for force, or (duration, maxSpeed) for kinematic targets.
};

struct InxPhyGpuJointParameterUpdate
{
    uint32_t world;
    uint32_t offset; // In ModelWords records within one world.
    std::variant<ModelWords, ModelJointVectors, InxPhyGpuDistanceSpring, ModelSwingTwistControls, ModelSixDOFControls>
        value;
    std::array<uint32_t, 2> dynamicEndpoints{NoModelIndex, NoModelIndex};
};

struct InxPhyGpuDeviceBodyExchange
{
    uint32_t world;
    std::vector<uint32_t> bodies;
    // World COM, xyzw rotation and world linear/angular velocity in four float4 blocks.
    PhysicsDeviceBufferRange motion;
    // Linear and angular impulse about the COM, six float32 values per target body.
    PhysicsDeviceBufferRange impulses;
    // Optional explicit float32 start offset per body in impulses.buffer.
    std::vector<uint32_t> impulseFloatOffsets{};
};

struct InxPhyGpuFixedStageWork
{
    uint32_t substep;
    PhysicsParticipantStage stage;
    std::vector<rhi::ComputeBufferUpdate> updates{};
    std::vector<rhi::ComputeDispatchDesc> dispatches{};
    std::optional<InxPhyGpuDeviceBodyExchange> bodies{};
};

enum class InxPhyGpuBodyPublication
{
    None,
    Device,
    Cpu,
    Status, // Keep body rows device-resident and read only the per-world headers.
};

struct InxPhyGpuBodyState
{
    ModelPose pose;
    ModelVector centerOfMass;    // xyz center of mass, w is 1.0 for a sleeping body.
    ModelVector linearVelocity;  // w carries dynamic quiet time or the kinematic velocity mode.
    ModelVector angularVelocity; // w carries the dynamic contact count or the edited support's fixed-step marker.
};

struct PreparedInxPhyGpuStep
{
    std::unique_ptr<InxPhyGpuStep> step;
    // Submit once before the first step. The queue orders the initial values with later steps.
    std::shared_ptr<rhi::PreparedComputeBatch> initialize;
};

struct InxPhyGpuStateHandoff
{
    struct PoseTarget
    {
        uint32_t world, offset;
        ModelWords orientation;
    };

    struct WorldClockSeed
    {
        uint32_t world;
        float clock;
        uint32_t fixedStep;
    };

    struct Source
    {
        std::shared_ptr<rhi::ComputeBuffer> states, pendingWrenches;
        enum : uint32_t
        {
            ShapeEdited = 1u,
            MotionTypeChanged = 2u
        };
        // Each world starts with {destination world, accepted host step}. Body zero
        // holds its device clock header. Other rows hold {source uint4 address, flags}.
        // NoModelIndex keeps the authored seed or an already uploaded host clock.
        std::vector<std::array<uint32_t, 2>> addresses;
        std::shared_ptr<rhi::ComputeBuffer> jointParameters;
        std::vector<std::array<uint32_t, 2>> worldAnchorCopies;
        std::shared_ptr<rhi::ComputeBuffer> jointState, jointReaction;
        std::vector<std::array<uint32_t, 2>> jointStateCopies;
        std::shared_ptr<rhi::ComputeBuffer> generalizedPositions, generalizedVelocities, generalizedForces;
        // Source, destination and count for position, then for velocity and applied force.
        // A zero position count transfers free-root forces alone.
        std::vector<std::array<uint32_t, 6>> generalizedCopies;
    };
    std::vector<Source> sources;
    std::vector<PoseTarget> poseTargets{};
    std::vector<WorldClockSeed> worldClocks{};
    std::shared_ptr<const std::vector<ModelWords>> sharedConvexSource{};
    std::shared_ptr<rhi::ComputeBuffer> sharedConvexModel{};
    using ScratchPorts = std::vector<std::pair<std::string, std::shared_ptr<rhi::ComputeBuffer>>>;
    std::shared_ptr<const ScratchPorts> reusableScratchPorts{};
    // Indexed by AVBD color. Only the single-world uniforms are independent of model size.
    using SingleWorldAvbdColors = std::vector<std::shared_ptr<rhi::ComputeBuffer>>;
    SingleWorldAvbdColors singleWorldAvbdColors{};
};

/// Resident state and fixed-step work for worlds that share one compiled model.
struct InxPhyGpuStepInitialWorld
{
    const InxPhyGpuWorldInitialState *state;
    const InxPhyGpuModel *model;
};

class InxPhyGpuStep
{
  public:
    /// Resident rigid dynamics with optional collision detection and constraint response.
    [[nodiscard]] static PreparedInxPhyGpuStep
    Build(rhi::ComputeHost &host, ShaderCodeTarget target, const InxPhyGpuModel &model, uint32_t worlds, float timestep,
          const ModelVector &gravity, const InxPhyGpuCollisionModel *collision = nullptr,
          InxPhyGpuCollisionCapacity capacity = {}, const InxPhyGpuContactSolver *solver = nullptr,
          InxPhyGpuRayBatchLayout rayLayout = {}, uint32_t bodyCommandCapacity = 0, bool contactReports = false,
          uint32_t substeps = 1, const InxPhyGpuStateHandoff &handoff = {}, InxPhyGpuSleepSettings sleep = {},
          const std::vector<InxPhyGpuStepInitialWorld> &initialWorlds = {});

    /// Compile the same selected programs without allocating simulation buffers
    /// or consuming initial state. A later Build reuses the device-local kernels.
    [[nodiscard]] static std::shared_ptr<rhi::PreparedComputeBatch>
    PreparePrograms(rhi::ComputeHost &host, ShaderCodeTarget target, const InxPhyGpuModel &model,
                    const InxPhyGpuWorldInitialState &initial, PhysicsFixedInputs input,
                    const InxPhyGpuCollisionModel &collision, InxPhyGpuCollisionCapacity capacity,
                    const InxPhyGpuContactSolver &solver, uint32_t substeps);

    /// Model-independent programs used by every controlled scene step. This
    /// retains only shared kernels; it creates no numerical storage or World.
    [[nodiscard]] static std::pair<uint32_t, std::shared_ptr<rhi::PreparedComputeBatch>>
    PrepareCoreScenePrograms(rhi::ComputeHost &host, ShaderCodeTarget target, uint32_t substeps,
                             bool independentRigidDynamics, bool sceneDynamics, bool triangleMeshes);
    [[nodiscard]] static std::shared_ptr<rhi::PreparedComputeBatch> PrepareStartupPrograms(rhi::ComputeHost &host,
                                                                                           ShaderCodeTarget target);

    // Exact resident solver state for one world. Transient contact/constraint rows
    // are rebuilt on the next step; warmstart acceleration and sleep history persist.
    /// Capacity handoff retains initialization's logical clock/header seeds,
    /// including a quiescent world's host-advanced accepted ordinal.
    [[nodiscard]] std::vector<rhi::ComputeBufferRead> SnapshotRanges(uint32_t world, bool capacityHandoff = false,
                                                                     const InxPhyGpuStep *sourceLayout = nullptr) const;
    [[nodiscard]] std::vector<std::vector<uint8_t>> CaptureWorldState(uint32_t world) const;
    void ValidateWorldState(uint32_t world, const std::vector<std::vector<uint8_t>> &state) const;
    [[nodiscard]] rhi::SubmissionTicket
    RestoreWorldState(uint32_t world, const std::vector<std::vector<uint8_t>> &state, uint64_t snapshotId = 0) const;
    struct SnapshotBatchEntry
    {
        uint32_t world = 0;
        uint32_t maskIndex = 0;
        uint64_t snapshotId = 0;
        const std::vector<std::vector<uint8_t>> *state = nullptr;
        const std::vector<rhi::ComputeBufferUpdate> *additionalRanges = nullptr;
    };
    [[nodiscard]] std::shared_ptr<rhi::ComputeKernel> GetMaskedRestoreKernel() const;
    [[nodiscard]] rhi::SubmissionTicket RestoreWorldsBatch(const std::vector<SnapshotBatchEntry> &entries) const;
    [[nodiscard]] rhi::SubmissionTicket RestoreWorldsDeviceMask(const std::shared_ptr<rhi::ComputeBuffer> &maskBuffer,
                                                                uint64_t maskByteOffset, uint32_t maskMode,
                                                                const std::vector<SnapshotBatchEntry> &entries,
                                                                std::vector<rhi::ComputeBufferUpdate> uploads) const;

    void PrepareSceneFixedPipelines() const;
    void PrepareInitialFixedBlock(bool hasCommands, bool reportContacts) const;

    /// The ordered snapshot holds qpos, qvel, clocks and, with contact response, a uint32 status per world.
    [[nodiscard]] std::shared_ptr<rhi::PreparedComputeBatch>
    Prepare(bool publish, std::vector<rhi::ComputeBufferUpdate> updates = {}) const;

    /// Commands for one body retain their submitted order. A rejected world
    /// restores its previous motions along with its fixed clock.
    /// Changed fields of selected input rows apply to this step and remain until replaced.
    [[nodiscard]] std::shared_ptr<rhi::PreparedComputeBatch>
    PrepareControlled(std::vector<InxPhyGpuBodyCommand> commands, InxPhyGpuBodyPublication publication,
                      std::vector<rhi::ComputeBufferUpdate> updates = {}, bool captureContacts = false,
                      std::vector<InxPhyGpuJointParameterUpdate> jointUpdates = {},
                      const std::vector<InxPhyGpuFixedInputUpdate> &fixedInputs = {},
                      std::vector<InxPhyGpuFixedStageWork> projectStages = {},
                      std::vector<rhi::ComputeDispatchDesc> outputDispatches = {}, uint32_t fixedTicks = 1,
                      std::vector<rhi::ComputeBufferRead> outputReads = {},
                      const std::vector<uint32_t> &enabledWorlds = {}, uint32_t activeWorlds = 0,
                      bool statusPackedWithOutput = false,
                      std::shared_ptr<InxPhyGpuConstraintTape> *constraintTape = nullptr) const;

    /// Absolute edits and impulses publish new poses at the current fixed time.
    /// Time-dependent force and movement commands are admitted by the fixed step.
    [[nodiscard]] std::shared_ptr<rhi::PreparedComputeBatch>
    PrepareEdits(std::vector<InxPhyGpuBodyCommand> commands,
                 std::vector<InxPhyGpuJointParameterUpdate> jointUpdates = {},
                 std::vector<rhi::ComputeBufferUpdate> updates = {},
                 std::vector<InxPhyGpuFixedStageWork> deviceStages = {}) const;

    /// A reporting step appends device counts to its receipt. Publish the
    /// accepted records in substep/world order through one host readback.
    [[nodiscard]] std::shared_ptr<rhi::PreparedComputeBatch>
    PrepareContactReports(const std::vector<uint32_t> &acceptedCounts, uint32_t inlineCount) const;
    [[nodiscard]] std::shared_ptr<rhi::PreparedComputeBatch>
    ReadSingleSliceContactReports(uint32_t count, rhi::ComputeReadback &prefix,
                                  std::vector<InxPhyGpuContactReport> &reports) const;
    [[nodiscard]] bool HasContactReports() const noexcept
    {
        return bool(m_reports.records);
    }
    void SeedContactReadback(uint64_t previousRecords) noexcept
    {
        // Only predict the first transfer. Each step still validates the real count
        // and reads any outstanding records from its own device storage.
        const bool singleSlice = m_reports.countsBytes == sizeof(uint32_t);
        m_contactReadbackPrefix.Observe(previousRecords,
                                        singleSlice ? m_reports.capacity : InlineContactReportCapacity);
    }
    [[nodiscard]] uint32_t ContactReportFilterWordsPerWorld() const noexcept
    {
        return m_reports.filterWordsPerWorld;
    }
    [[nodiscard]] uint32_t ContactReportStationaryWordsPerWorld() const noexcept
    {
        return m_reports.stationaryWordsPerWorld;
    }
    void AppendContactReportFilter(std::vector<rhi::ComputeBufferUpdate> &updates, uint32_t world,
                                   const std::vector<uint32_t> &words) const;
    [[nodiscard]] const std::shared_ptr<rhi::ComputeBuffer> &JointState() const noexcept
    {
        return m_sceneJoints.state;
    }
    [[nodiscard]] const std::shared_ptr<rhi::ComputeBuffer> &JointReactions() const noexcept
    {
        return m_sceneJoints.reaction;
    }
    [[nodiscard]] uint32_t ReactionJointCount() const noexcept
    {
        return m_sceneJoints.count;
    }
    [[nodiscard]] uint32_t Substeps() const noexcept
    {
        return m_substeps.count;
    }

    /// World-major body rows (including the world row), followed by one
    /// ModelWords record per world with the clock bits, solver status and accepted step ordinal.
    [[nodiscard]] std::shared_ptr<rhi::ComputeBuffer> BodyStates() const noexcept;
    [[nodiscard]] rhi::ComputeBufferRead WorldHeaders() const;
    [[nodiscard]] InxPhyGpuParticleGeometry PublishedParticleGeometry() const;
    [[nodiscard]] const std::shared_ptr<rhi::ComputeBuffer> &PendingWrenches() const noexcept
    {
        return m_controls.pendingWrenches;
    }
    [[nodiscard]] const std::shared_ptr<rhi::ComputeBuffer> &SceneJointParameters() const noexcept
    {
        return m_sceneJoints.parameters;
    }
    [[nodiscard]] const std::shared_ptr<const std::vector<ModelWords>> &SharedConvexSource() const noexcept
    {
        return m_sharedConvexSource;
    }
    [[nodiscard]] std::shared_ptr<rhi::ComputeBuffer> FrozenConvexModelBuffer() const
    {
        return m_convexModelBuffer ? m_convexModelBuffer->Freeze() : nullptr;
    }
    [[nodiscard]] const std::shared_ptr<const InxPhyGpuStateHandoff::ScratchPorts> &
    ReusableScratchPorts() const noexcept
    {
        return m_reusableScratchPorts;
    }
    [[nodiscard]] InxPhyGpuStateHandoff::SingleWorldAvbdColors FrozenSingleWorldAvbdColors() const
    {
        InxPhyGpuStateHandoff::SingleWorldAvbdColors colors;
        colors.reserve(m_singleWorldAvbdColors.size());
        for (const auto &buffer : m_singleWorldAvbdColors)
            colors.push_back(buffer->Freeze());
        return colors;
    }

    [[nodiscard]] PhysicsGpuJointMotionRead PrepareJointMotion(const PhysicsGpuPoseSource &source,
                                                               const std::vector<uint32_t> &rows, bool readback) const;
    void AppendFixedJointMotion(const PhysicsGpuPoseSource &source, const std::vector<uint32_t> &rows,
                                std::shared_ptr<rhi::ComputeBuffer> &requestCache,
                                std::shared_ptr<rhi::ComputeBuffer> &outputCache,
                                std::vector<rhi::ComputeBufferUpdate> &updates,
                                std::vector<rhi::ComputeDispatchDesc> &dispatches,
                                std::vector<rhi::ComputeBufferRead> &reads) const;

    /// Enqueue after the state to query. Device consumers enqueue before the next
    /// batch that writes the same hit buffer. A CPU publication pins its own snapshot.
    [[nodiscard]] std::shared_ptr<rhi::PreparedComputeBatch>
    PrepareRays(bool publish, std::vector<rhi::ComputeBufferUpdate> updates = {}) const;

    /// Query a frozen scene publication. Only the selected world is refit
    /// and only the requested ray prefix is dispatched or read back.
    [[nodiscard]] InxPhyGpuPreparedRayBatch
    PreparePublishedRays(const PhysicsGpuPoseSource &source, uint32_t rayCount, bool publish,
                         std::vector<rhi::ComputeBufferUpdate> updates = {},
                         const InxPhyGpuDeviceRays *deviceRays = nullptr,
                         const PhysicsDeviceRayOutputs *outputs = nullptr, uint32_t allHitCapacity = 0,
                         const std::vector<InxPhyGpuRay> *hostRays = nullptr) const;
    [[nodiscard]] InxPhyGpuPreparedBodyBounds PreparePublishedBodyBounds(const PhysicsGpuPoseSource &source,
                                                                         const ModelVector &minimum,
                                                                         const ModelVector &maximum, uint32_t layers,
                                                                         bool triggers) const;

    [[nodiscard]] std::shared_ptr<rhi::PreparedComputeBatch>
    PreparePublishedClosestPoint(const PhysicsGpuPoseSource &source, const ModelVector &point, uint32_t first,
                                 uint32_t end, bool closedMesh) const;
    [[nodiscard]] std::shared_ptr<rhi::PreparedComputeBatch>
    PreparePublishedOverlap(const PhysicsGpuPoseSource &source, const InxPhyGpuQueryVolume &volume) const;
    [[nodiscard]] std::shared_ptr<rhi::PreparedComputeBatch>
    PreparePublishedShapeCast(ShaderCodeTarget target, const PhysicsGpuPoseSource &source,
                              const InxPhyGpuQueryVolume &volume, const ModelVector &direction, float maximum,
                              const std::vector<ModelWords> &exclusions,
                              const std::function<uint32_t(uint32_t)> &bodyId) const;
    [[nodiscard]] const InxPhyGpuRayBuffers &Rays() const noexcept
    {
        return m_rays;
    }

    [[nodiscard]] const std::shared_ptr<rhi::ComputeBuffer> &Positions() const noexcept;
    [[nodiscard]] const std::shared_ptr<rhi::ComputeBuffer> &Velocities() const noexcept;
    [[nodiscard]] const std::shared_ptr<rhi::ComputeBuffer> &AppliedForces() const noexcept;
    [[nodiscard]] const ModelDimensions &Dimensions() const noexcept
    {
        return m_dimensions;
    }
    [[nodiscard]] uint32_t WorldCount() const noexcept
    {
        return m_controls.worlds;
    }
    [[nodiscard]] const InxPhyGpuContactStream &Contacts() const noexcept
    {
        return m_contacts;
    }
    [[nodiscard]] std::shared_ptr<rhi::PreparedComputeBatch> PrepareFixedStatusDetails() const;
    [[nodiscard]] const std::shared_ptr<rhi::ComputeBuffer> &FixedStatus() const noexcept
    {
        return m_controls.fixedStatus;
    }
    [[nodiscard]] bool SupportsQuiescentFixedSkip() const noexcept
    {
        return m_controls.quiescentEligible && static_cast<bool>(m_controls.fixedStatus);
    }
    void AppendWorldClockSync(std::vector<rhi::ComputeBufferUpdate> &updates,
                              const std::vector<InxPhyGpuStateHandoff::WorldClockSeed> &clocks) const;

  private:
    [[nodiscard]] static PreparedInxPhyGpuStep
    Build(rhi::ComputeHost &host, ShaderCodeTarget target, const InxPhyGpuModel &model, uint32_t worlds, float timestep,
          const ModelVector &gravity, const InxPhyGpuCollisionModel *collision, InxPhyGpuCollisionCapacity capacity,
          const InxPhyGpuContactSolver *solver, InxPhyGpuRayBatchLayout rayLayout, uint32_t bodyCommandCapacity,
          bool contactReports, uint32_t substeps, const InxPhyGpuStateHandoff &handoff, InxPhyGpuSleepSettings sleep,
          const std::vector<InxPhyGpuStepInitialWorld> &initialWorlds,
          std::vector<std::shared_ptr<rhi::ComputeKernel>> *programs);

    struct BodyCommandStreams
    {
        std::shared_ptr<rhi::ComputeBuffer> commands, spans, saved;
        uint32_t capacity = 0;
    };
    struct BodyControls
    {
        BodyCommandStreams streams;
        std::shared_ptr<rhi::ComputeBuffer> states, activity, pendingWrenches, fixedStatus, enabledWorlds;
        std::shared_ptr<rhi::ComputeBuffer> clocks, fixedSteps;
        rhi::ComputeDispatchDesc apply, edit, finish, publish, publishWithStatus, deviceMotion, deviceImpulse;
        rhi::ComputeDispatchDesc clearResetWarmstart, planWorlds;
        std::vector<uint8_t> motion;
        uint32_t worlds = 0;
        uint32_t bodyCount = 0;
        bool hasPositions = false, hasVelocities = false;
        bool hasKinematicPoses = false, hasStaticPoses = false;
        bool hasEditableBodies = false;
        bool quiescentEligible = false;
    };
    struct ContactReports
    {
        std::shared_ptr<rhi::ComputeBuffer> records, counts, filter, inlineRecords;
        std::vector<rhi::ComputeDispatchDesc> clear;
        std::vector<rhi::ComputeDispatchDesc> capture;
        std::vector<rhi::ComputeDispatchDesc> appendSwept;
        uint64_t countsOffset = 0, countsBytes = 0;
        uint32_t capacity = 0;
        uint32_t filterWordsPerWorld = 0;
        uint32_t stationaryWordsPerWorld = 0;
    };
    struct SceneJoints
    {
        std::shared_ptr<rhi::ComputeBuffer> parameters, descriptors;
        std::shared_ptr<rhi::ComputeBuffer> state, reaction;
        uint32_t count = 0;
        std::shared_ptr<rhi::ComputeKernel> motionKernel;
        uint32_t stride = 0;

        void Append(std::vector<rhi::ComputeBufferUpdate> &updates,
                    std::vector<InxPhyGpuJointParameterUpdate> values) const;
    };
    struct FixedSubsteps
    {
        uint32_t count = 1;
        size_t collisionPasses = 0;
        std::shared_ptr<rhi::ComputeBuffer> admittedRows;
        std::vector<rhi::ComputeDispatchDesc> begin;
        std::vector<rhi::ComputeDispatchDesc> continueWindow;
        rhi::ComputeDispatchDesc drive, advance, restore, clock;
        rhi::ComputeDispatchDesc advanceKinematics, restoreKinematics;
        rhi::ComputeDispatchDesc restoreJointReactions;
    };
    struct FixedInputs
    {
        std::shared_ptr<rhi::ComputeBuffer> timestep, substep, gravity, constraints;
        ModelWords constraintDefaults{};

        void Append(std::vector<rhi::ComputeBufferUpdate> &updates,
                    const std::vector<InxPhyGpuFixedInputUpdate> &values, uint32_t substeps) const;
    };

    using SubstepStages = std::array<std::vector<rhi::ComputeDispatchDesc>, 4>;
    [[nodiscard]] std::shared_ptr<InxPhyGpuConstraintTape> RecordConstraints(std::vector<SubstepStages> &stages) const;
    enum class FixedPart
    {
        Initial,
        Continuing,
        ContactReports,
        ContinuingContactReports
    };
    enum class SolverPart
    {
        Whole,
        Collision,
        Dynamics
    };
    struct FixedBlocks
    {
        uint32_t worlds = 0;
        std::array<std::shared_ptr<rhi::ComputeDispatchBlock>, 4> fixed{};
        std::array<std::shared_ptr<rhi::ComputeDispatchBlock>, 3> solver{};
    };
    void AppendFixedWork(std::vector<rhi::ComputeDispatchDesc> &, uint32_t spans, bool captureContacts,
                         const BodyCommandStreams &streams, FixedBlocks &cache, std::vector<SubstepStages> stages = {},
                         std::vector<rhi::ComputeDispatchBlockUse> *blocks = nullptr) const;
    void AppendNumericalWork(std::vector<rhi::ComputeDispatchDesc> &dispatches, uint32_t worlds) const;
    void LimitAdmittedDispatches(std::vector<rhi::ComputeDispatchDesc> &dispatches, size_t first,
                                 uint32_t worlds) const;
    [[nodiscard]] std::vector<SubstepStages> PrepareFixedStages(std::vector<InxPhyGpuFixedStageWork>,
                                                                std::vector<InxPhyGpuBodyCommand> &,
                                                                std::vector<rhi::ComputeBufferUpdate> &) const;
    [[nodiscard]] const BodyCommandStreams &BodyCommandStorage(size_t count) const;
    void BindBodyCommandStreams(rhi::ComputeDispatchDesc &dispatch, const BodyCommandStreams &streams,
                                uint32_t commands, uint32_t spans) const;
    uint32_t AppendBodyCommands(std::vector<InxPhyGpuBodyCommand> commands, bool integrate,
                                const BodyCommandStreams &streams, std::vector<rhi::ComputeBufferUpdate> &updates,
                                std::vector<rhi::ComputeDispatchDesc> &dispatches) const;
    void AppendJointEdits(std::vector<rhi::ComputeBufferUpdate> &updates,
                          std::vector<InxPhyGpuJointParameterUpdate> jointUpdates) const;
    void AppendBodyPublication(std::vector<rhi::ComputeDispatchDesc> &dispatches, bool includeStatus) const;
    [[nodiscard]] FixedBlocks &BlocksForWorldCount(uint32_t worlds) const;
    [[nodiscard]] const std::shared_ptr<rhi::ComputeDispatchBlock> &FixedBlock(FixedBlocks &cache,
                                                                               FixedPart part) const;
    [[nodiscard]] const std::shared_ptr<rhi::ComputeDispatchBlock> &SolverBlock(FixedBlocks &cache,
                                                                                SolverPart part) const;

    InxPhyGpuStep(std::shared_ptr<rhi::ComputeWorkInstance> work, rhi::ComputeDispatchDesc snapshot, uint32_t positions,
                  uint32_t velocities, uint32_t appliedForces, InxPhyGpuContactStream contacts,
                  InxPhyGpuRayBuffers rays, std::vector<rhi::ComputeDispatchDesc> rayWork, BodyControls controls,
                  ContactReports reports, FixedSubsteps substeps, SceneJoints sceneJoints,
                  InxPhyGpuPublishedRayQuery publishedRays, FixedInputs fixedInputs);

    std::shared_ptr<rhi::ComputeWorkInstance> m_work;
    rhi::ComputeDispatchDesc m_snapshot;
    uint32_t m_positions;
    uint32_t m_velocities;
    uint32_t m_appliedForces;
    InxPhyGpuContactStream m_contacts;
    InxPhyGpuRayBuffers m_rays;
    std::vector<rhi::ComputeDispatchDesc> m_rayWork;
    BodyControls m_controls;
    mutable BodyCommandStreams m_expandedBodyCommands;
    ContactReports m_reports;
    mutable ContactReportReadbackPrefix m_contactReadbackPrefix;
    ConstraintTapeBuffers<std::shared_ptr<rhi::ComputeBuffer>> m_constraintSources;
    uint32_t m_constraintRowCapacity = 0;
    uint32_t m_contactCapacity = 0;
    uint32_t m_constraintColumnCapacity = 0;
    bool m_rigidContactColumns = false;
    mutable std::shared_ptr<rhi::ComputeBuffer> m_packedContactReports;
    FixedSubsteps m_substeps;
    mutable std::array<FixedBlocks, 4> m_fixedBlocks;
    mutable size_t m_nextSparseBlock = 0;
    struct VramSnapshotTemplate
    {
        std::shared_ptr<rhi::ComputeBuffer> buffer;
        std::vector<uint64_t> sliceOffsets;
    };
    [[nodiscard]] const VramSnapshotTemplate &
    EnsureVramSnapshotTemplate(uint64_t snapshotId, const std::vector<std::vector<uint8_t>> &state,
                               std::vector<rhi::ComputeBufferUpdate> &uploads) const;

    SceneJoints m_sceneJoints;
    InxPhyGpuPublishedRayQuery m_publishedRays;
    FixedInputs m_fixedInputs;
    std::shared_ptr<const std::vector<ModelWords>> m_sharedConvexSource;
    std::shared_ptr<rhi::ComputeBuffer> m_convexModelBuffer;
    std::shared_ptr<const InxPhyGpuStateHandoff::ScratchPorts> m_reusableScratchPorts;
    InxPhyGpuStateHandoff::SingleWorldAvbdColors m_singleWorldAvbdColors;
    ModelDimensions m_dimensions{};
    ShaderCodeTarget m_shaderTarget{ShaderCodeTarget::SpirV};
    mutable std::unordered_map<uint64_t, VramSnapshotTemplate> m_vramSnapshots;
    mutable std::deque<uint64_t> m_vramSnapshotOrder;
    mutable uint64_t m_ephemeralSnapshotSeed = 0;
    mutable std::shared_ptr<rhi::ComputeKernel> m_maskedRestoreKernel;
};

} // namespace infernux::physics::inxphygpu
