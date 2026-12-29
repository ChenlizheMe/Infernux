// SPDX-FileCopyrightText: 2026 Infernux contributors
// SPDX-License-Identifier: Apache-2.0

#include "InxPhyGpuSceneRuntime.h"
#include "../../ArticulationBody.h"
#include "../../GameObject.h"
#include "../../Rigidbody.h"
#include "../PhysicsParticipant.h"
#include "../PhysicsWorld.h"
#include "InxPhyGpuContactPublication.h"
#include "contact_report_layout.slang"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <core/config/EngineConfig.h>
#include <cstring>
#include <map>
#include <set>
#include <stdexcept>
#include <unordered_map>

#if defined(__ANDROID__)
#include <SDL3/SDL_log.h>
#define INX_CCD_DIAG(...) SDL_LogWarn(SDL_LOG_CATEGORY_APPLICATION, "InfernuxCCD " __VA_ARGS__)
#else
#define INX_CCD_DIAG(...) static_cast<void>(0)
#endif

namespace infernux::physics::inxphygpu
{

namespace
{

bool SameBodyTarget(const PhysicsTargetReference &a, const PhysicsTargetReference &b)
{
    // Handoff compares targets, not liveness. Distinct retired references
    // still resolve to the same null target as in the full registry check.
    return a.SameComponentIdentity(b) || a.GetComponent() == b.GetComponent();
}

struct AtomicReadbackBucket
{
    std::atomic<uint64_t> packets{0};
    std::atomic<uint64_t> standalonePackets{0};
    std::atomic<uint64_t> transferBytes{0};
    std::atomic<uint64_t> payloadBytes{0};
    std::atomic<uint64_t> hostWaitNs{0};
    std::atomic<uint64_t> packetWallNs{0};
    std::atomic<uint64_t> hostReadNs{0};
    std::atomic<uint64_t> hostDecodeNs{0};
};

constexpr size_t kReadbackPurposeCount = static_cast<size_t>(InxPhyGpuReadbackPurpose::Count);
std::array<AtomicReadbackBucket, kReadbackPurposeCount> g_readbackBuckets{};

const char *ReadbackPurposeName(InxPhyGpuReadbackPurpose purpose) noexcept
{
    switch (purpose) {
    case InxPhyGpuReadbackPurpose::FixedSummary:
        return "fixed_summary";
    case InxPhyGpuReadbackPurpose::FixedStatusDetails:
        return "fixed_status_details";
    case InxPhyGpuReadbackPurpose::JointStateReactions:
        return "joint_state_reactions";
    case InxPhyGpuReadbackPurpose::ObservedMotion:
        return "observed_motion";
    case InxPhyGpuReadbackPurpose::ObservedJoints:
        return "observed_joints";
    case InxPhyGpuReadbackPurpose::ParticleInline:
        return "particle_inline";
    case InxPhyGpuReadbackPurpose::ContactReportsInline:
        return "contact_reports_inline";
    case InxPhyGpuReadbackPurpose::ContactReportsOverflow:
        return "contact_reports_overflow";
    case InxPhyGpuReadbackPurpose::ConsumerContinuation:
        return "consumer_continuation";
    case InxPhyGpuReadbackPurpose::StagingPreserve:
        return "staging_preserve";
    case InxPhyGpuReadbackPurpose::HostBodiesInline:
        return "host_bodies_inline";
    case InxPhyGpuReadbackPurpose::ExplicitQueries:
        return "explicit_queries";
    case InxPhyGpuReadbackPurpose::Count:
        break;
    }
    return "unknown";
}

uint64_t SteadyClockNs() noexcept
{
    return static_cast<uint64_t>(
        std::chrono::duration_cast<std::chrono::nanoseconds>(std::chrono::steady_clock::now().time_since_epoch())
            .count());
}

void RecordReadbackStats(InxPhyGpuReadbackPurpose purpose, uint64_t packets, uint64_t standalonePackets,
                         uint64_t transferBytes, uint64_t payloadBytes, uint64_t hostWaitNs, uint64_t packetWallNs,
                         uint64_t hostReadNs, uint64_t hostDecodeNs = 0) noexcept
{
    auto &b = g_readbackBuckets[static_cast<size_t>(purpose)];
    if (packets)
        b.packets.fetch_add(packets, std::memory_order_relaxed);
    if (standalonePackets)
        b.standalonePackets.fetch_add(standalonePackets, std::memory_order_relaxed);
    if (transferBytes)
        b.transferBytes.fetch_add(transferBytes, std::memory_order_relaxed);
    if (payloadBytes)
        b.payloadBytes.fetch_add(payloadBytes, std::memory_order_relaxed);
    if (hostWaitNs)
        b.hostWaitNs.fetch_add(hostWaitNs, std::memory_order_relaxed);
    if (packetWallNs)
        b.packetWallNs.fetch_add(packetWallNs, std::memory_order_relaxed);
    if (hostReadNs)
        b.hostReadNs.fetch_add(hostReadNs, std::memory_order_relaxed);
    if (hostDecodeNs)
        b.hostDecodeNs.fetch_add(hostDecodeNs, std::memory_order_relaxed);
}

} // namespace

void ResetInxPhyGpuReadbackStats() noexcept
{
    for (auto &b : g_readbackBuckets) {
        b.packets.store(0, std::memory_order_relaxed);
        b.standalonePackets.store(0, std::memory_order_relaxed);
        b.transferBytes.store(0, std::memory_order_relaxed);
        b.payloadBytes.store(0, std::memory_order_relaxed);
        b.hostWaitNs.store(0, std::memory_order_relaxed);
        b.packetWallNs.store(0, std::memory_order_relaxed);
        b.hostReadNs.store(0, std::memory_order_relaxed);
        b.hostDecodeNs.store(0, std::memory_order_relaxed);
    }
}

std::vector<InxPhyGpuReadbackStatsEntry> SnapshotInxPhyGpuReadbackStats(bool reset)
{
    std::vector<InxPhyGpuReadbackStatsEntry> out;
    out.reserve(kReadbackPurposeCount);
    for (size_t i = 0; i < kReadbackPurposeCount; ++i) {
        auto &b = g_readbackBuckets[i];
        InxPhyGpuReadbackStatsEntry entry;
        entry.purpose = ReadbackPurposeName(static_cast<InxPhyGpuReadbackPurpose>(i));
        if (reset) {
            entry.packets = b.packets.exchange(0, std::memory_order_relaxed);
            entry.standalonePackets = b.standalonePackets.exchange(0, std::memory_order_relaxed);
            entry.transferBytes = b.transferBytes.exchange(0, std::memory_order_relaxed);
            entry.payloadBytes = b.payloadBytes.exchange(0, std::memory_order_relaxed);
            entry.hostWaitNs = b.hostWaitNs.exchange(0, std::memory_order_relaxed);
            entry.packetWallNs = b.packetWallNs.exchange(0, std::memory_order_relaxed);
            entry.hostReadNs = b.hostReadNs.exchange(0, std::memory_order_relaxed);
            entry.hostDecodeNs = b.hostDecodeNs.exchange(0, std::memory_order_relaxed);
        } else {
            entry.packets = b.packets.load(std::memory_order_relaxed);
            entry.standalonePackets = b.standalonePackets.load(std::memory_order_relaxed);
            entry.transferBytes = b.transferBytes.load(std::memory_order_relaxed);
            entry.payloadBytes = b.payloadBytes.load(std::memory_order_relaxed);
            entry.hostWaitNs = b.hostWaitNs.load(std::memory_order_relaxed);
            entry.packetWallNs = b.packetWallNs.load(std::memory_order_relaxed);
            entry.hostReadNs = b.hostReadNs.load(std::memory_order_relaxed);
            entry.hostDecodeNs = b.hostDecodeNs.load(std::memory_order_relaxed);
        }
        out.push_back(entry);
    }
    return out;
}

InxPhyGpuSceneSetup BuildInxPhyGpuSceneSetup(ContactStreamIdentity identity,
                                             std::vector<InxPhyGpuRegisteredBody> bodies,
                                             const std::vector<InxPhyGpuSceneActor> &actors,
                                             std::vector<InxPhyGpuTopologyJoint> proposedJoints,
                                             const PhysicsColliderPairs &ignoredColliders, float contactDistance,
                                             const InxPhyGpuFixedPublication *previous)
{
    const auto accepted = previous ? previous->FindAcceptedWorld(identity) : std::nullopt;
    if (previous ? !accepted : identity.fixedStepIndex != 0)
        throw std::logic_error("inxphygpu topology requires the last accepted world publication");

    std::unordered_map<uint32_t, uint32_t> rowById;
    if (!proposedJoints.empty()) {
        rowById.reserve(bodies.size());
        for (uint32_t row = 0; row < bodies.size(); ++row)
            rowById.emplace(bodies[row].bodyId, row);
    }

    std::vector<InxPhyGpuSceneJoint> joints;
    std::vector<InxPhyGpuRegisteredJoint> jointOwners;
    joints.reserve(proposedJoints.size());
    jointOwners.reserve(proposedJoints.size());
    for (auto &proposed : proposedJoints) {
        const auto owner = rowById.find(proposed.ownerBody);
        const auto connected = rowById.find(proposed.connectedBody);
        if (owner == rowById.end() || (proposed.connectedBody != NoModelIndex && connected == rowById.end()))
            continue;
        const auto connectedRow = connected == rowById.end() ? NoModelIndex : connected->second;
        auto &joint = joints.emplace_back(InxPhyGpuSceneJoint{owner->second, connectedRow, proposed.ownerAnchor,
                                                              proposed.enableCollision, std::move(proposed.settings)});
        joint.ownerLocalAnchor = proposed.ownerLocalAnchor;
        joint.breakForce = proposed.breakForce;
        joint.breakTorque = proposed.breakTorque;
        joint.observeReaction = proposed.observeReaction;
        joint.startsBroken = proposed.startsBroken;
        joint.retainBreakState =
            proposed.startsBroken || (previous && previous->IsJointBroken(identity.worldId, proposed.id));
        if (accepted) {
            joint.reference = previous->FindJointReference(*accepted, proposed.id);
            joint.captureWorldAnchor = !joint.reference && connectedRow == NoModelIndex &&
                                       !std::holds_alternative<InxPhyGpuSceneDistance>(joint.settings);
        }
        jointOwners.push_back({proposed.id, static_cast<uint32_t>(jointOwners.size()),
                               InxPhyGpuJointPoseTarget{std::move(proposed.poseTarget)}});
    }

    auto initial = std::make_shared<InxPhyGpuWorldInitialState>();
    auto model = std::make_shared<InxPhyGpuSceneModel>(
        BuildInxPhyGpuSceneModel(actors, joints, ignoredColliders, contactDistance, *initial));
    for (auto &joint : jointOwners)
        if (model->jointBindings[joint.authorRow].poseTargetOffset == NoModelIndex)
            joint.authoredPose.reset();
    jointOwners.erase(
        std::remove_if(jointOwners.begin(), jointOwners.end(),
                       [&](const auto &joint) { return model->jointBindings[joint.authorRow].row == NoModelIndex; }),
        jointOwners.end());
    static std::atomic<uint64_t> s_nextTopologyGeneration{1};
    const auto generation = s_nextTopologyGeneration.fetch_add(1, std::memory_order_relaxed);
    return {model,
            {identity.worldId, std::move(bodies), std::move(jointOwners), identity.simulationEpoch, std::move(initial),
             generation, model}};
}

struct InxPhyGpuSceneLayout
{
    struct World
    {
        static constexpr uint32_t kMaxDenseBodyId = 131072u;
        struct SurfaceGeometryRange
        {
            uint64_t generation = 0;
            uint32_t first = 0;
            uint32_t second = 0;
        };
        std::vector<InxPhyGpuRegisteredBody> bodies; // Device row, including world row zero.
        std::vector<uint32_t> denseRows;
        std::unordered_map<uint32_t, uint32_t> sparseRows;
        std::unordered_map<uint32_t, uint32_t> freeArticulationForces; // Body row to generalized force offset.
        std::unordered_map<uint64_t, InxPhyGpuSceneJointBinding> joints;
        std::vector<std::array<float, 2>> surfaceParameters; // Cooked geometry rows.
        std::vector<PhysicsGpuMotionBinding> motion;
        uint64_t topologyGeneration = 0;
        std::vector<std::pair<uint64_t, SurfaceGeometryRange>> surfaceRanges{};

        [[nodiscard]] bool InsertBodyRow(uint32_t bodyId, uint32_t row)
        {
            if (bodyId < kMaxDenseBodyId) {
                if (bodyId >= denseRows.size())
                    denseRows.resize(static_cast<size_t>(bodyId) + 1u, UINT32_MAX);
                if (denseRows[bodyId] != UINT32_MAX)
                    return false;
                denseRows[bodyId] = row;
                return true;
            }
            return sparseRows.emplace(bodyId, row).second;
        }

        [[nodiscard]] std::optional<uint32_t> BodyRow(uint32_t bodyId) const
        {
            if (bodyId < denseRows.size()) {
                const uint32_t row = denseRows[bodyId];
                return row == UINT32_MAX ? std::nullopt : std::make_optional(row);
            }
            if (bodyId < kMaxDenseBodyId || sparseRows.empty())
                return std::nullopt;
            const auto found = sparseRows.find(bodyId);
            return found == sparseRows.end() ? std::nullopt : std::make_optional(found->second);
        }

        [[nodiscard]] bool SameBodyRows(const World &other) const noexcept
        {
            if (bodies.size() != other.bodies.size())
                return false;
            for (size_t row = 0; row < bodies.size(); ++row) {
                if (bodies[row].bodyId != other.bodies[row].bodyId)
                    return false;
            }
            return true;
        }

        [[nodiscard]] const SurfaceGeometryRange *FindSurfaceRange(uint64_t colliderId) const noexcept
        {
            const auto it = std::lower_bound(surfaceRanges.begin(), surfaceRanges.end(), colliderId,
                                             [](const auto &entry, uint64_t id) noexcept { return entry.first < id; });
            return (it != surfaceRanges.end() && it->first == colliderId) ? &it->second : nullptr;
        }

        [[nodiscard]] std::optional<PhysicsGpuBodyPoseBinding> FindPoseBody(PhysicsActorHandle actor,
                                                                            uint32_t bodyId) const
        {
            const auto row = BodyRow(bodyId);
            if (!row || bodies[*row].actor != actor)
                return std::nullopt;
            return PhysicsGpuBodyPoseBinding{bodyId, *row};
        }

        [[nodiscard]] std::vector<uint32_t> ResolveExchangeBodies(const std::vector<uint32_t> &ids) const
        {
            std::vector<uint32_t> result;
            result.reserve(ids.size());
            for (const auto id : ids) {
                const auto row = BodyRow(id);
                if (!row)
                    throw std::invalid_argument("inxphygpu rigid exchange requires enrolled body identities");
                result.push_back(*row);
            }
            return result;
        }
    };
    struct Geometry
    {
        uint32_t body, surface, subshape;
        uint32_t layers, flags;
        ModelVector halfBounds, boundsCenter, material;
        JPH::RefConst<JPH::Shape> shape;
        glm::vec3 centerOfMassOffset;
        glm::quat localRotation;
    };
    enum class Drive : uint8_t
    {
        None,
        Kinematic,
        Static,
    };
    struct ReducedJoint
    {
        uint32_t parent = 0;
        ModelJointType type = ModelJointType::Free;
        uint32_t positionOffset = 0, velocityOffset = 0;
        ModelPose bind;
        ModelVector anchor{}, axis{};

        [[nodiscard]] bool SameCoordinates(const ReducedJoint &other) const noexcept
        {
            return type == other.type && anchor == other.anchor && axis == other.axis &&
                   bind.position == other.bind.position &&
                   (bind.rotation == other.bind.rotation ||
                    std::equal(bind.rotation.begin(), bind.rotation.end(), other.bind.rotation.begin(),
                               [](float a, float b) { return a == -b; }));
        }
    };
    std::vector<World> worlds;
    // Immutable after admission. Consecutive ranges avoid a heap allocation
    // per body each time a shape enters or leaves the broad phase.
    std::vector<size_t> surfaceOffsets;
    std::vector<std::pair<uint32_t, uint32_t>> colliderGeometry;
    std::unordered_map<uint64_t, uint32_t> worldRows;
    std::vector<Geometry> geometries;
    struct BoxGeometry
    {
        uint32_t geometry;
        PhysicsGpuBoxAuthor shape;
    };
    std::vector<uint32_t> boxOffsets;
    std::vector<BoxGeometry> boxes;
    std::vector<PhysicsGpuMotionBinding> motion;
    std::vector<Drive> drive;
    std::vector<uint32_t> articulationDriveOffsets;
    std::vector<ReducedJoint> reducedJoints;
    uint32_t positionStride = 0, velocityStride = 0;
    uint32_t jointParameterStride = 0;

    [[nodiscard]] ModelVector Material(uint32_t world, uint32_t geometry) const
    {
        auto material = geometries.at(geometry).material;
        const auto &surface = worlds.at(world).surfaceParameters.at(geometry);
        material[0] = surface[0];
        material[1] = surface[1];
        return material;
    }

    [[nodiscard]] RaycastHit ResolveHit(uint32_t world, const InxPhyGpuRayHit &record) const
    {
        RaycastHit hit;
        const auto geometry = record.identity[0];
        if (geometry == NoModelIndex)
            return hit;
        const auto &leaf = geometries[geometry];
        const auto &binding = worlds[world].bodies[leaf.body];
        hit.distance = record.normalDistance[3];
        hit.normal = {record.normalDistance[0], record.normalDistance[1], record.normalDistance[2]};
        hit.bodyId = binding.bodyId;
        hit.subShapeId = record.identity[2];
        hit.triangleIndex = record.identity[3];
        if (!binding.surfaces.empty()) {
            const auto &surface = binding.surfaces[leaf.surface];
            hit.target = surface.target;
            hit.gameObjectId = surface.gameObjectId;
            hit.colliderId = surface.colliderId;
            hit.gameObject = hit.target.GetGameObject();
            hit.collider = hit.target.GetCollider();
        }
        return hit;
    }

    [[nodiscard]] std::optional<std::pair<uint32_t, uint32_t>> ColliderRange(uint32_t world, uint32_t body, uint64_t id,
                                                                             uint64_t generation) const
    {
        const auto &layout = worlds.at(world);
        const auto row = layout.BodyRow(body);
        if (!row)
            return std::nullopt;
        const auto &surfaces = layout.bodies[*row].surfaces;
        const auto surface = std::find_if(surfaces.begin(), surfaces.end(), [&](const auto &identity) {
            return identity.colliderId == id && identity.generation == generation;
        });
        if (surface == surfaces.end())
            return std::nullopt;
        const auto range = colliderGeometry[surfaceOffsets[*row] + (surface - surfaces.begin())];
        return range.first == NoModelIndex ? std::nullopt : std::make_optional(range);
    }

    [[nodiscard]] bool CanDrive(uint32_t body, bool temporaryStatic) const
    {
        return drive[body] == (temporaryStatic ? Drive::Static : Drive::Kinematic);
    }

    [[nodiscard]] uint32_t WorldRow(uint64_t id) const
    {
        const auto found = worldRows.find(id);
        if (found == worldRows.end())
            throw std::invalid_argument("inxphygpu operation requires an enrolled world");
        return found->second;
    }

    void AppendQueuedImpulses(const std::vector<InxPhyGpuSceneImpulseBatch> &batches,
                              std::vector<InxPhyGpuFixedStageWork> &stages) const
    {
        stages.reserve(stages.size() + batches.size());
        for (const auto &batch : batches) {
            const auto world = WorldRow(batch.worldId);
            InxPhyGpuDeviceBodyExchange exchange{world, {}, {}, batch.input};
            exchange.bodies.reserve(batch.bodyIds.size());
            exchange.impulseFloatOffsets.reserve(batch.bodyIds.size());
            for (size_t i = 0; i < batch.bodyIds.size(); ++i) {
                const auto row = worlds[world].BodyRow(batch.bodyIds[i]);
                if (row && drive[*row] == Drive::None) {
                    exchange.bodies.push_back(*row);
                    exchange.impulseFloatOffsets.push_back(batch.sourceFloatOffsets[i]);
                }
            }
            if (exchange.bodies.empty())
                continue;
            exchange.impulses.buffer = exchange.impulses.buffer->Freeze();
            stages.push_back({batch.substep, PhysicsParticipantStage::Predict, {}, {}, std::move(exchange)});
        }
    }
};

std::optional<InxPhyGpuFixedPublication::JointReactionRange>
InxPhyGpuFixedPublication::ObservedJointReactions(uint64_t worldId) const
{
    ResolveRestoredJointState();
    const auto world = WorldRow(worldId);
    if (world >= m_jointReactions.size())
        return std::nullopt;
    const auto &values = m_jointReactions[world];
    if (values.empty())
        return std::nullopt;
    return JointReactionRange{values.data(), values.data() + values.size()};
}

bool InxPhyGpuFixedPublication::IsJointBroken(uint64_t worldId, uint64_t jointId) const
{
    ResolveRestoredJointState();
    if (!m_reactionJointCount || !m_layout)
        return false;
    const auto world = m_layout->worldRows.find(worldId);
    if (world == m_layout->worldRows.end())
        return false;
    const auto joint = m_layout->worlds[world->second].joints.find(jointId);
    if (joint == m_layout->worlds[world->second].joints.end())
        return false;
    const auto row = uint64_t{world->second} * m_reactionJointCount + joint->second.row;
    return row < m_jointStates.size() && m_jointStates[row][0] != 0u;
}

struct InxPhyGpuScenePoseTargets
{
    using World = std::unordered_map<uint64_t, glm::quat>;
    std::vector<std::shared_ptr<const World>> worlds;
};

struct InxPhyGpuSceneKinematicTargets
{
    struct Entry
    {
        PhysicsBodyCommand::KinematicMove move{};
        std::array<PhysicsTargetSource, 2> targets;
    };
    std::map<std::pair<uint32_t, uint32_t>, Entry> rows;
};

namespace
{
ModelWords ReadWorldHeader(const uint8_t *data)
{
    ModelWords header;
    std::memcpy(&header, data, sizeof(header));
    return header;
}

float WorldHeaderTime(const ModelWords &header)
{
    float seconds;
    std::memcpy(&seconds, header.data(), sizeof(seconds));
    return seconds;
}

InxPhyGpuBodyPoseRows MakeRenderPoseRows(std::shared_ptr<rhi::ComputeBuffer> states,
                                         const std::shared_ptr<const InxPhyGpuSceneLayout> &layout,
                                         uint32_t bodiesPerWorld)
{
    const auto rows = uint64_t{bodiesPerWorld} * layout->worlds.size();
    if (rows > UINT32_MAX / PhysicsGpuPoseSource::RowWords)
        throw std::length_error("GPU physics render batch exceeds its body row index range");
    return {{std::move(states), 0, static_cast<uint32_t>(rows)}, layout};
}

void CompleteAuthoredTarget(const PhysicsTargetSource &source, uint8_t channel)
{
    const auto *author = source.Get();
    if (auto *body = author ? dynamic_cast<Rigidbody *>(author->rigidbody.GetComponent()) : nullptr)
        body->CompletePhysicsTarget(source, channel);
}

ModelWords PackPoseTarget(const InxPhyGpuSceneJointBinding &joint, const glm::quat &relative)
{
    const auto &frame = joint.reference;
    const auto target =
        frame.captureWorldAnchor
            ? glm::normalize(relative)
            : glm::normalize(glm::conjugate(frame.connected.orientation) * relative * frame.owner.orientation);
    const ModelVector values{target.w, target.x, target.y, target.z};
    ModelWords words;
    std::memcpy(words.data(), values.data(), sizeof(words));
    return words;
}

InxPhyGpuHostBody DecodeHostBody(const InxPhyGpuBodyState &raw, uint32_t bodyId, uint64_t shapeRevision)
{
    const auto vector = [](const ModelVector &v) { return glm::vec3(v[0], v[1], v[2]); };
    const auto &q = raw.pose.rotation;
    return {{bodyId, vector(raw.pose.position), glm::quat(q[0], q[1], q[2], q[3])},
            shapeRevision,
            vector(raw.centerOfMass),
            vector(raw.linearVelocity),
            vector(raw.angularVelocity),
            raw.centerOfMass[3] != 0.0f};
}
} // namespace

std::optional<PhysicsGpuBodyPoseBinding> InxPhyGpuBodyPoseRows::FindBody(uint64_t worldId, PhysicsActorHandle actor,
                                                                         uint32_t bodyId) const
{
    const auto world = layout->WorldRow(worldId);
    const auto &mapping = layout->worlds[world];
    auto binding = mapping.FindPoseBody(actor, bodyId);
    if (binding)
        binding->row += static_cast<uint32_t>(world * mapping.bodies.size());
    return binding;
}

std::optional<PhysicsGpuMotionBinding> InxPhyGpuBodyPoseRows::FindMotion(uint64_t worldId, uint32_t bodyId) const
{
    const auto world = layout->WorldRow(worldId);
    const auto &mapping = layout->worlds[world];
    const auto row = mapping.BodyRow(bodyId);
    if (!row)
        return std::nullopt;
    const auto &motion = mapping.motion.empty() ? layout->motion : mapping.motion;
    auto binding = motion[*row];
    binding.pose.id = bodyId;
    binding.pose.row += static_cast<uint32_t>(world * mapping.bodies.size());
    binding.shapeRevision = mapping.bodies[*row].shapeRevision;
    return binding;
}

std::optional<uint32_t> InxPhyGpuFixedPublication::FindAcceptedWorld(ContactStreamIdentity identity) const
{
    if (!m_layout)
        return std::nullopt;
    const auto found = m_layout->worldRows.find(identity.worldId);
    if (found == m_layout->worldRows.end())
        return std::nullopt;
    const auto &world = worlds[found->second];
    if (world.projectStateInvalidated || world.identity.simulationEpoch != identity.simulationEpoch ||
        world.identity.fixedStepIndex != identity.fixedStepIndex)
        return std::nullopt;
    return found->second;
}

uint32_t InxPhyGpuFixedPublication::WorldRow(uint64_t worldId) const
{
    return m_layout->WorldRow(worldId);
}

std::vector<rhi::ComputeBufferRead> InxPhyGpuFixedPublication::TakeCapacityState(uint32_t world)
{
    (void)worlds.at(world);
    if (world >= m_capacityState.size())
        return {};
    return std::exchange(m_capacityState[world], {});
}

std::optional<InxPhyGpuFixedPublication::MotionRange> InxPhyGpuFixedPublication::ObservedMotion(uint64_t worldId) const
{
    if (m_observedMotionRanges.empty())
        return std::nullopt;
    const auto [first, count] = m_observedMotionRanges[WorldRow(worldId)];
    if (count == 0)
        return std::nullopt;
    const auto *begin = m_observedMotion.data() + first;
    return MotionRange{begin, begin + count};
}

std::optional<InxPhyGpuFixedPublication::JointMotionRange>
InxPhyGpuFixedPublication::ObservedJointMotion(uint64_t worldId) const
{
    if (m_observedJointRanges.empty())
        return std::nullopt;
    const auto [first, count] = m_observedJointRanges[WorldRow(worldId)];
    if (count == 0)
        return std::nullopt;
    const auto *begin = m_observedJoints.data() + first;
    return JointMotionRange{begin, begin + count};
}

std::optional<InxPhyGpuSceneJointReference> InxPhyGpuFixedPublication::FindJointReference(uint32_t world,
                                                                                          uint64_t jointId) const
{
    const auto &joints = m_layout->worlds.at(world).joints;
    const auto found = joints.find(jointId);
    return found == joints.end() ? std::nullopt : std::make_optional(found->second.reference);
}

PhysicsGpuPoseSource InxPhyGpuFixedPublication::PoseSource(uint32_t world) const
{
    (void)worlds.at(world);
    return {bodyStates, uint64_t{world} * bodiesPerWorld, bodiesPerWorld};
}

InxPhyGpuBodyPoseRows InxPhyGpuFixedPublication::RenderPoseRows() const
{
    return MakeRenderPoseRows(bodyStates, m_layout, bodiesPerWorld);
}

std::optional<PhysicsGpuBodyPoseBinding>
InxPhyGpuFixedPublication::FindPoseBody(uint32_t world, PhysicsActorHandle actor, uint32_t bodyId) const
{
    return m_layout->worlds.at(world).FindPoseBody(actor, bodyId);
}

bool InxPhyGpuFixedPublication::HasUneditedBody(uint32_t world, PhysicsActorHandle actor, uint32_t bodyId,
                                                uint64_t shapeRevision) const noexcept
{
    if (!m_layout || world >= m_layout->worlds.size())
        return false;
    const auto &mapping = m_layout->worlds[world];
    const auto row = mapping.BodyRow(bodyId);
    if (!row || mapping.bodies[*row].shapeRevision != shapeRevision)
        return false;
    return mapping.FindPoseBody(actor, bodyId).has_value();
}

PhysicsGpuMotionExport InxPhyGpuFixedPublication::GatherMotion(uint32_t world,
                                                               const std::vector<uint32_t> &bodies) const
{
    PhysicsGpuMotionExport result{PoseSource(world), {}};
    const auto &layout = m_layout->worlds[world];
    result.bodies.reserve(bodies.size());
    for (const auto id : bodies) {
        const auto row = layout.BodyRow(id);
        if (!row)
            throw std::invalid_argument("inxphygpu motion selection requires an accepted body in the selected world");
        const auto &motion = layout.motion.empty() ? m_layout->motion : layout.motion;
        auto &binding = result.bodies.emplace_back(motion[*row]);
        binding.pose.id = id;
        binding.shapeRevision = layout.bodies[*row].shapeRevision;
    }
    return result;
}

PhysicsGpuBoxExport InxPhyGpuFixedPublication::GatherBoxes(uint32_t world, const std::vector<uint32_t> &bodies,
                                                           bool includeTriggers) const
{
    PhysicsGpuBoxExport result{PoseSource(world), {}};
    const auto &layout = m_layout->worlds[world];
    for (size_t index = 0; index < bodies.size(); ++index) {
        const auto row = layout.BodyRow(bodies[index]);
        if (!row)
            throw std::invalid_argument("inxphygpu box selection requires an accepted body in the selected world");
        for (uint32_t i = m_layout->boxOffsets[*row]; i < m_layout->boxOffsets[*row + 1]; ++i) {
            const auto &box = m_layout->boxes[i];
            if (includeTriggers || !box.shape.trigger) {
                auto author = box.shape;
                const auto material = m_layout->Material(world, box.geometry);
                author.friction = material[0];
                author.bounciness = material[1];
                result.boxes.push_back({*row, static_cast<uint32_t>(index), author});
            }
        }
    }
    return result;
}

void InxPhyGpuFixedPublication::PublishContacts(uint32_t world, PhysicsContactPublication &destination,
                                                const PhysicsContactPublication::Policy &policy)
{
    const auto &fixed = worlds.at(world);
    if (!m_integrated || fixed.status != 0)
        throw std::logic_error("Contact publication requires an accepted inxphygpu fixed step");
    if (!policy.Requested()) {
        destination.PublishEmpty(fixed.identity);
        return;
    }
    if (m_quiescentSkipped) {
        destination.PublishUnchanged(fixed.identity, policy);
        return;
    }
    if (contacts.size() != size_t{substeps} * worlds.size())
        throw std::logic_error("Accepted inxphygpu step does not carry the requested contact reports");
    struct ResolveCtx
    {
        const std::remove_reference_t<decltype(m_layout->worlds[world])> *layout;
        const std::remove_reference_t<decltype(m_layout->geometries)> *geometries;
    } resolveCtx{&m_layout->worlds[world], &m_layout->geometries};
    const auto resolveSurface = [](const void *raw, uint32_t geometry) -> PhysicsContactPublication::Surface {
        const auto &ctx = *static_cast<const ResolveCtx *>(raw);
        const auto &shape = (*ctx.geometries)[geometry];
        const auto &surface = ctx.layout->bodies[shape.body].surfaces[shape.surface];
        return {surface.colliderId, surface.generation};
    };
    const auto resolveEndpoint = [](const void *raw, uint32_t geometry) -> PhysicsContactPublication::Endpoint {
        const auto &ctx = *static_cast<const ResolveCtx *>(raw);
        const auto &shape = (*ctx.geometries)[geometry];
        const auto &body = ctx.layout->bodies[shape.body];
        const auto &surface = body.surfaces[shape.surface];
        return PhysicsContactPublication::Endpoint{body.bodyId,        shape.subshape, surface.colliderId,
                                                   surface.generation, surface.target, body.bodyTarget};
    };
    struct StationaryCtx
    {
        const std::remove_reference_t<decltype(m_layout->worlds[world])> *layout = nullptr;
        const uint32_t *modelBits = nullptr;
        uint32_t modelWordCount = 0;
        const uint32_t *denseBodyIdBits = nullptr;
        uint32_t denseBodyIdLimit = 0;

        [[nodiscard]] bool IsBodyStationary(uint32_t bodyId) const noexcept
        {
            if (bodyId < denseBodyIdLimit)
                return (denseBodyIdBits[bodyId >> 5u] & (1u << (bodyId & 31u))) != 0u;
            if (bodyId == UINT32_MAX)
                return modelWordCount != 0u && (modelBits[0] & 1u) != 0u;
            const auto row = layout->BodyRow(bodyId);
            if (!row || (*row >> 5u) >= modelWordCount)
                return false;
            return (modelBits[*row >> 5u] & (1u << (*row & 31u))) != 0u;
        }
    };
    static thread_local std::vector<uint32_t> denseStationaryByBodyId;
    StationaryCtx statCtx{};
    PhysicsContactPublication::StationaryPairPredicate stationaryPairFn = nullptr;
    const uint64_t decodeStartNs = SteadyClockNs();
    if (world < stationaryReportBodies.size() && !stationaryReportBodies[world].empty()) {
        const auto &modelBits = stationaryReportBodies[world];
        const auto &worldLayout = m_layout->worlds[world];
        constexpr uint32_t kMaxDenseBodyId = 131072u;
        uint32_t maxDenseId = 0u;
        bool hasDenseIds = false;
        const uint32_t bodyLimit = std::min<uint32_t>(bodiesPerWorld, static_cast<uint32_t>(modelBits.size() * 32u));
        for (uint32_t row = 1u; row < bodyLimit; ++row) {
            if ((modelBits[row >> 5u] & (1u << (row & 31u))) == 0u)
                continue;
            const uint32_t bid = worldLayout.bodies[row].bodyId;
            if (bid < kMaxDenseBodyId) {
                maxDenseId = std::max(maxDenseId, bid);
                hasDenseIds = true;
            }
        }
        const uint32_t denseWords = hasDenseIds ? ((maxDenseId >> 5u) + 1u) : 0u;
        denseStationaryByBodyId.assign(denseWords, 0u);
        if (denseWords != 0u) {
            for (uint32_t row = 1u; row < bodyLimit; ++row) {
                if ((modelBits[row >> 5u] & (1u << (row & 31u))) == 0u)
                    continue;
                const uint32_t bid = worldLayout.bodies[row].bodyId;
                if (bid < kMaxDenseBodyId)
                    denseStationaryByBodyId[bid >> 5u] |= (1u << (bid & 31u));
            }
        }
        statCtx.layout = &worldLayout;
        statCtx.modelBits = modelBits.data();
        statCtx.modelWordCount = static_cast<uint32_t>(modelBits.size());
        statCtx.denseBodyIdBits = denseWords != 0u ? denseStationaryByBodyId.data() : nullptr;
        statCtx.denseBodyIdLimit = denseWords * 32u;
        stationaryPairFn = [](const void *raw, uint32_t bodyA, uint32_t bodyB) -> bool {
            const auto &c = *static_cast<const StationaryCtx *>(raw);
            return c.IsBodyStationary(bodyA) && c.IsBodyStationary(bodyB);
        };
    }
    destination.Publish(
        fixed.identity, policy, substeps,
        [&](uint32_t substep) {
            const auto &reports = contacts[size_t{substep} * worlds.size() + world];
            return DecodeInxPhyGpuContactFrameFast(reports, resolveCtx.geometries->size(), &resolveCtx, resolveSurface,
                                                   resolveEndpoint, policy);
        },
        stationaryPairFn, stationaryPairFn ? &statCtx : nullptr);
    const uint64_t decodeEndNs = SteadyClockNs();
    RecordReadbackStats(InxPhyGpuReadbackPurpose::ContactReportsInline, 0, 0, 0, 0, 0, 0, 0,
                        decodeEndNs >= decodeStartNs ? decodeEndNs - decodeStartNs : 0);
}

std::vector<InxPhyGpuHostBody> InxPhyGpuSceneBodyRead::ReadHostBodies() const
{
    const uint64_t readStartNs = SteadyClockNs();
    std::vector<bool> sleeping;
    const auto samples = m_motion.Read(&sleeping);
    std::vector<InxPhyGpuHostBody> bodies;
    bodies.reserve(samples.size());
    for (size_t index = 0; index < samples.size(); ++index) {
        const auto &body = samples[index];
        bodies.push_back({{body.bodyId, body.position, body.rotation},
                          body.shapeRevision,
                          body.centerOfMass,
                          body.linearVelocity,
                          body.angularVelocity,
                          sleeping[index]});
    }
    const uint64_t readEndNs = SteadyClockNs();
    const uint64_t transferBytes = packet ? packet->GetTransferBytes() : 0;
    RecordReadbackStats(InxPhyGpuReadbackPurpose::ExplicitQueries, packet ? 1 : 0, packet ? 1 : 0, transferBytes,
                        bodies.size() * sizeof(InxPhyGpuHostBody), 0, 0,
                        readEndNs >= readStartNs ? readEndNs - readStartNs : 0);
    return bodies;
}

std::vector<PhysicsShapeState> InxPhyGpuSceneShapeRead::ReadHostShapes() const
{
    if (m_leaves.empty())
        return {};
    const auto body = m_motion.Read().front();
    const auto &surfaces = m_layout->worlds[m_world].bodies[m_body].surfaces;
    std::vector<PhysicsShapeState> shapes;
    shapes.reserve(m_leaves.size());
    for (const auto row : m_leaves) {
        const auto &leaf = m_layout->geometries[row];
        auto &state = shapes.emplace_back();
        if (!surfaces.empty())
            state.collider = surfaces[leaf.surface].target.GetCollider();
        state.memberIndex = leaf.surface;
        state.layerBit = leaf.layers;
        state.trigger = (leaf.flags & 2u) != 0;
        state.moving = (leaf.flags & 1u) == 0;
        state.geometry = PhysicsShapeGeometry::DescribeLeaf(*leaf.shape);
        state.center = body.centerOfMass + body.rotation * leaf.centerOfMassOffset;
        state.rotation = glm::normalize(body.rotation * leaf.localRotation);
        state.bodyCenterOfMass = body.centerOfMass;
        state.linearVelocity = body.linearVelocity;
        state.angularVelocity = body.angularVelocity;
        const auto material = m_layout->Material(m_world, row);
        state.friction = material[0];
        state.bounciness = material[1];
        state.frictionCombine = static_cast<uint32_t>(material[2]);
        state.bounceCombine = static_cast<uint32_t>(material[3]);
    }
    return shapes;
}

std::vector<RaycastHit> InxPhyGpuSceneRayBatch::ReadHostHits(uint32_t *total) const
{
    if (!m_layout)
        throw std::logic_error("inxphygpu scene ray batch has no host results");
    std::vector<InxPhyGpuRayHit> records(m_allHitCapacity ? size_t{m_allHitCapacity} + 1 : query.count);
    query.packet->Readback(0)->ReadInto(records.data(), records.size() * sizeof(InxPhyGpuRayHit));
    const auto count = m_allHitCapacity ? records.front().identity[0] : query.count;
    if (total)
        *total = count;
    std::vector<RaycastHit> hits(m_allHitCapacity ? std::min(count, m_allHitCapacity) : count);
    for (size_t index = 0; index < hits.size(); ++index) {
        auto &hit = hits[index];
        hit = m_layout->ResolveHit(m_world, records[index + (m_allHitCapacity != 0)]);
        const auto &line = m_lines[m_allHitCapacity ? 0 : index];
        if (hit.bodyId != UINT32_MAX)
            hit.point = line.origin + line.direction * hit.distance;
    }
    return hits;
}

RaycastHit InxPhyGpuSceneRayBatch::ReadHostHit() const
{
    InxPhyGpuRayHit record;
    query.packet->Readback(0)->ReadInto(&record, sizeof(record));
    auto hit = m_layout->ResolveHit(m_world, record);
    if (hit.bodyId != UINT32_MAX)
        hit.point = m_lines.front().origin + m_lines.front().direction * hit.distance;
    return hit;
}

std::vector<Collider *> InxPhyGpuSceneVolumeRead::ReadOverlaps() const
{
    std::vector<Collider *> colliders;
    if (!packet)
        return colliders;
    const auto &world = m_layout->worlds[m_world];
    const auto count = static_cast<uint32_t>(m_layout->geometries.size());
    for (const auto row : ReadInxPhyGpuSelection(*packet, count)) {
        const auto &leaf = m_layout->geometries[row];
        const auto &surfaces = world.bodies[leaf.body].surfaces;
        if (!surfaces.empty())
            if (auto *collider = surfaces[leaf.surface].target.GetCollider())
                colliders.push_back(collider);
    }
    return colliders;
}

RaycastHit InxPhyGpuSceneVolumeRead::ReadCast() const
{
    if (!packet)
        return {};
    InxPhyGpuShapeCastHit record;
    packet->Readback(0)->ReadInto(&record, sizeof(record));
    if (record.point[3] != 0.0f)
        throw std::runtime_error("inxphygpu shape cast did not converge");
    auto hit = m_layout->ResolveHit(m_world, record.surface);
    if (hit.bodyId != UINT32_MAX)
        hit.point = {record.point[0], record.point[1], record.point[2]};
    return hit;
}

InxPhyGpuSceneRuntime::InxPhyGpuSceneRuntime(FrameWorkOwner &work, rhi::ComputeHost &host, ShaderCodeTarget target,
                                             const InxPhyGpuSceneModel &scene,
                                             std::vector<InxPhyGpuRegisteredWorld> worlds, float timestep,
                                             const ModelVector &gravity, InxPhyGpuCollisionCapacity collisionCapacity,
                                             const InxPhyGpuContactSolver &solver, uint32_t commandCapacity,
                                             bool contactReports, uint32_t substeps, InxPhyGpuRayBatchLayout rayLayout,
                                             const std::vector<InxPhyGpuScenePredecessor> &predecessors)
    : m_work(work), m_host(host), m_target(target), m_bodyCount(scene.model.dimensions.state[2]),
      m_contactReportsConfigured(contactReports), m_commandCapacity(commandCapacity), m_rayLayout(rayLayout),
      m_capacityBodyRows(m_bodyCount),
      m_solverLayout{collisionCapacity, solver.rowsPerWorld, solver.columnsPerWorld, substeps}
{
    if (worlds.empty() || commandCapacity == 0)
        throw std::invalid_argument("inxphygpu scene requires worlds and a body command capacity");
    if (!predecessors.empty() && predecessors.size() != worlds.size())
        throw std::invalid_argument("inxphygpu predecessor table must follow the destination world order");
    const auto predecessor = [&](size_t world) {
        return predecessors.empty() ? nullptr : predecessors[world].publication;
    };
    auto layout = std::make_shared<InxPhyGpuSceneLayout>();
    layout->jointParameterStride = scene.model.SceneJointParameterStride();
    layout->positionStride = scene.model.dimensions.state[0];
    layout->velocityStride = scene.model.dimensions.state[1];
    if (scene.model.articulationDriveOffset != NoModelIndex) {
        layout->articulationDriveOffsets.resize(m_bodyCount, NoModelIndex);
        layout->reducedJoints.resize(m_bodyCount);
    }
    layout->worlds.reserve(worlds.size());
    layout->worldRows.reserve(worlds.size());
    m_acceptedWorlds.reserve(worlds.size());
    layout->geometries.reserve(scene.geometries.size());
    layout->surfaceOffsets.resize(size_t(m_bodyCount) + 1);
    for (const auto &body : scene.bodies)
        layout->surfaceOffsets[body.bodyRow + 1] = body.surfaceCount;
    for (size_t row = 1; row < layout->surfaceOffsets.size(); ++row)
        layout->surfaceOffsets[row] += layout->surfaceOffsets[row - 1];
    layout->colliderGeometry.resize(layout->surfaceOffsets.back(), {NoModelIndex, 0});
    // Model body rows may be permuted by the hierarchy. Preserve the geometry
    // order within each body's box range without a separate allocation per body.
    layout->boxOffsets.resize(size_t(m_bodyCount) + 1);
    for (const auto &shape : scene.model.geometries)
        if (shape.indices[1] == Box)
            ++layout->boxOffsets[shape.indices[0] + 1];
    for (size_t row = 1; row < layout->boxOffsets.size(); ++row)
        layout->boxOffsets[row] += layout->boxOffsets[row - 1];
    layout->boxes.resize(layout->boxOffsets.back());
    auto nextBox = layout->boxOffsets;
    layout->motion.reserve(m_bodyCount);
    layout->drive.resize(m_bodyCount);
    for (uint32_t row = 0; row < m_bodyCount; ++row) {
        const auto &body = scene.model.bodies[row];
        if (!layout->articulationDriveOffsets.empty() && body.hierarchy[0] != 0 && body.hierarchy[1] != NoModelIndex) {
            layout->articulationDriveOffsets[row] = scene.model.articulationDriveOffset + body.hierarchy[1];
            if (body.hierarchy[2] == 1u) {
                const auto &joint = scene.model.joints[body.hierarchy[1]];
                layout->reducedJoints[row] = {body.hierarchy[0], static_cast<ModelJointType>(joint.indices[0]),
                                              joint.indices[1],  joint.indices[2],
                                              body.pose,         joint.anchor,
                                              joint.axis};
            }
        }
        if (body.dofs[2] != 0)
            layout->drive[row] = InxPhyGpuSceneLayout::Drive::Static;
        else if (body.hierarchy[3] != NoModelIndex)
            layout->drive[row] = InxPhyGpuSceneLayout::Drive::Kinematic;
        auto &motion = layout->motion.emplace_back(PhysicsGpuMotionBinding{{UINT32_MAX, row}});
        const auto &inertia = body.inertiaMass;
        if (inertia[3] > 0) {
            motion.inverseMass = 1.0f / inertia[3];
            motion.inverseInertia = {1.0f / inertia[0], 1.0f / inertia[1], 1.0f / inertia[2]};
            const auto &rotation = body.inertiaPose.rotation;
            motion.inertiaFrame = {rotation[0], rotation[1], rotation[2], rotation[3]};
            motion.frozenTranslation = body.subtree[3] & 7u;
            motion.frozenRotation = (body.subtree[3] >> 3u) & 7u;
        }
    }
    for (uint32_t row = 0; row < scene.geometries.size(); ++row) {
        const auto &geometry = scene.geometries[row];
        const auto &shape = scene.model.geometries[row];
        const auto body = shape.indices[0];
        const auto &bounds = scene.collision.bounds[row];
        const auto &ray = scene.collision.rayGeometry[row];
        const auto &material = geometry.collider;
        layout->geometries.push_back(
            {body,
             geometry.surface,
             geometry.subShape,
             ray[1],
             ray[2],
             bounds.halfExtent,
             bounds.center,
             {material.friction, material.bounciness, static_cast<float>(material.frictionCombine),
              static_cast<float>(material.bounceCombine)},
             geometry.shape,
             geometry.centerOfMassOffset,
             geometry.localRotation});
        auto &range = layout->colliderGeometry[layout->surfaceOffsets[body] + geometry.surface];
        range.first = std::min(range.first, row);
        range.second = row + 1;
        if (shape.indices[1] != Box)
            continue;
        const auto &origin = shape.pose.position;
        const auto &center = scene.model.bodies[body].inertiaPose.position;
        const auto &rotation = shape.pose.rotation;
        const auto &size = scene.collision.shapes[row].size;
        layout->boxes[nextBox[body]++] = {row,
                                          {{origin[0] - center[0], origin[1] - center[1], origin[2] - center[2]},
                                           {rotation[0], rotation[1], rotation[2], rotation[3]},
                                           {size[0], size[1], size[2]},
                                           geometry.collider.friction,
                                           geometry.collider.bounciness,
                                           geometry.surface,
                                           geometry.collider.trigger}};
    }
    std::vector<InxPhyGpuStepInitialWorld> initialWorlds;
    initialWorlds.reserve(worlds.size());
    for (auto &source : worlds) {
        initialWorlds.push_back({source.initial.get(), source.model ? &source.model->model : &scene.model});
        const auto worldRow = static_cast<uint32_t>(layout->worlds.size());
        if (source.bodies.size() != scene.bodies.size() || !layout->worldRows.emplace(source.worldId, worldRow).second)
            throw std::invalid_argument("inxphygpu scene world does not match its shared model");
        InxPhyGpuSceneLayout::World world{std::vector<InxPhyGpuRegisteredBody>(m_bodyCount)};
        world.topologyGeneration = source.topologyGeneration;
        uint32_t maxDenseBodyId = 0u;
        bool hasDenseBodyIds = false;
        for (const auto &binding : source.bodies) {
            if (binding.bodyId < InxPhyGpuSceneLayout::World::kMaxDenseBodyId) {
                maxDenseBodyId = std::max(maxDenseBodyId, binding.bodyId);
                hasDenseBodyIds = true;
            }
        }
        if (hasDenseBodyIds)
            world.denseRows.assign(static_cast<size_t>(maxDenseBodyId) + 1u, UINT32_MAX);
        world.surfaceRanges.reserve(layout->colliderGeometry.size());
        const auto &bodyParameters = initialWorlds.back().model->bodies;
        if (bodyParameters.size() != m_bodyCount)
            throw std::invalid_argument("inxphygpu world motion parameters require the shared body count");
        const auto overrideCount = &bodyParameters == &scene.model.bodies ? 0u : m_bodyCount;
        for (uint32_t row = 0; row < overrideCount; ++row) {
            const auto &body = bodyParameters[row];
            const auto &sharedBody = scene.model.bodies[row];
            if (body.inertiaMass[3] <= 0.0f || (body.inertiaMass == sharedBody.inertiaMass &&
                                                body.inertiaPose.rotation == sharedBody.inertiaPose.rotation))
                continue;
            if (world.motion.empty())
                world.motion = layout->motion;
            auto &motion = world.motion[row];
            motion.inverseMass = 1.0f / body.inertiaMass[3];
            motion.inverseInertia = {1.0f / body.inertiaMass[0], 1.0f / body.inertiaMass[1],
                                     1.0f / body.inertiaMass[2]};
            const auto &rotation = body.inertiaPose.rotation;
            motion.inertiaFrame = {rotation[0], rotation[1], rotation[2], rotation[3]};
        }
        const auto &parameters =
            source.initial ? source.initial->sceneSurfaceParameters : scene.model.initial.sceneSurfaceParameters;
        if (!parameters.empty() && parameters.size() != scene.collision.materials.size())
            throw std::invalid_argument("inxphygpu world material rows must match the cooked collision topology");
        world.surfaceParameters.reserve(scene.geometries.size());
        for (size_t geometry = 0; geometry < scene.geometries.size(); ++geometry) {
            const auto &material = scene.collision.materials[geometry];
            world.surfaceParameters.push_back(parameters.empty()
                                                  ? std::array<float, 2>{material.friction[0], material.extra[2]}
                                                  : parameters[geometry]);
        }
        for (size_t index = 0; index < source.bodies.size(); ++index) {
            auto &binding = source.bodies[index];
            const auto &authored = scene.bodies[index];
            const auto row = authored.bodyRow;
            if (binding.bodyId == UINT32_MAX || !world.InsertBodyRow(binding.bodyId, row))
                throw std::invalid_argument("Duplicate or invalid inxphygpu scene body identity");
            if (!binding.surfaces.empty() && binding.surfaces.size() != authored.surfaceCount)
                throw std::invalid_argument("inxphygpu scene collider identities must match the shared model");
            const auto &modelBody = scene.model.bodies[row];
            if (modelBody.hierarchy[0] == 0u && modelBody.hierarchy[2] == 1u &&
                scene.model.joints[modelBody.hierarchy[1]].indices[0] == static_cast<uint32_t>(ModelJointType::Free) &&
                dynamic_cast<const ArticulationBody *>(binding.bodyTarget.GetComponent()))
                world.freeArticulationForces.emplace(row, modelBody.dofs[0]);
            for (size_t s = 0; s < binding.surfaces.size(); ++s) {
                const auto &surf = binding.surfaces[s];
                const auto &geomRange = layout->colliderGeometry[layout->surfaceOffsets[row] + s];
                if (geomRange.first < geomRange.second)
                    world.surfaceRanges.emplace_back(surf.colliderId,
                                                     InxPhyGpuSceneLayout::World::SurfaceGeometryRange{
                                                         surf.generation, geomRange.first, geomRange.second});
            }
            world.bodies[row] = std::move(binding);
        }
        if (world.surfaceRanges.size() > 1u) {
            std::sort(world.surfaceRanges.begin(), world.surfaceRanges.end(),
                      [](const auto &a, const auto &b) noexcept { return a.first < b.first; });
        }
        world.joints.reserve(source.joints.size());
        for (const auto &binding : source.joints) {
            const auto &joint = scene.jointBindings.at(binding.authorRow);
            if (joint.row == NoModelIndex || !world.joints.emplace(binding.jointId, joint).second)
                throw std::invalid_argument("Duplicate or invalid inxphygpu scene joint identity");
        }
        m_acceptedWorlds.push_back({{source.worldId, source.simulationEpoch, 0}});
        layout->worlds.push_back(std::move(world));
    }
    InxPhyGpuStateHandoff handoff;
    if (scene.model.sceneJointReactions) {
        const auto count = scene.model.sceneJoints[0][0];
        m_latestJointStates.resize(uint64_t{count} * worlds.size());
        m_latestJointValues.resize(2 * uint64_t{count} * worlds.size());
        for (size_t world = 0; world < worlds.size(); ++world) {
            const auto &initialState = worlds[world].initial ? *worlds[world].initial : scene.model.initial;
            if (initialState.sceneJointState.size() == count)
                std::copy(initialState.sceneJointState.begin(), initialState.sceneJointState.end(),
                          m_latestJointStates.begin() + world * count);
        }
    }
    uint64_t priorReportCount = 0;
    uint64_t addedBodies = 0;
    if (!predecessors.empty()) {
        InxPhyGpuSceneKinematicTargets retainedKinematic;
        std::unordered_map<const InxPhyGpuFixedPublication *, size_t> sources;
        for (size_t next = 0; next < worlds.size(); ++next) {
            const auto *previous = predecessor(next);
            if (!previous)
                continue;
            auto &accepted = m_acceptedWorlds[next];
            const auto old = previous->m_layout->worldRows.find(accepted.identity.worldId);
            if (old == previous->m_layout->worldRows.end())
                continue;
            const auto &prior = previous->worlds[old->second];
            if (prior.identity.simulationEpoch != accepted.identity.simulationEpoch)
                continue;
            if (prior.projectStateInvalidated)
                throw std::logic_error("inxphygpu cannot rebuild a scene after a rejected project step in its epoch");
            // Splits and merges can change the order and number of worlds in the batch.
            // Sum just the slices that belong to this particular continuing world.
            for (size_t slice = old->second; slice < previous->contacts.size(); slice += previous->worlds.size())
                priorReportCount += previous->contacts[slice].size();
            previous->ResolveRestoredJointState();
            const auto [source, inserted] = sources.emplace(previous, handoff.sources.size());
            if (inserted)
                handoff.sources.push_back(
                    {previous->bodyStates, previous->m_pendingWrenches, {}, previous->m_jointParameters, {}});
            auto &handoffSource = handoff.sources[source->second];
            handoffSource.jointState = previous->m_jointState;
            handoffSource.jointReaction = previous->m_jointReaction;
            auto &addresses = handoffSource.addresses;
            using Handoff = InxPhyGpuStateHandoff::Source;
            addresses.push_back({static_cast<uint32_t>(next), prior.solverStep});
            const auto first = addresses.size();
            addresses.resize(first + m_bodyCount, {NoModelIndex, Handoff::ShapeEdited});
            const uint64_t header = 5 * uint64_t{previous->bodiesPerWorld} * previous->worlds.size();
            accepted = prior;
            accepted.status = 0;
            accepted.attemptedFixedStepIndex = 0;
            if (prior.quiescentHeader) {
                handoff.worldClocks.push_back({static_cast<uint32_t>(next), prior.clockSeconds, prior.solverStep});
            } else {
                addresses[first][0] = static_cast<uint32_t>(header + old->second);
            }
            const auto &oldWorld = previous->m_layout->worlds[old->second];
            const auto newCount = layout->worlds[next].bodies.size();
            if (newCount > oldWorld.bodies.size())
                addedBodies += newCount - oldWorld.bodies.size();
            auto &anchorCopies = handoffSource.worldAnchorCopies;
            for (const auto &[id, joint] : layout->worlds[next].joints) {
                const auto retained = oldWorld.joints.find(id);
                if (scene.model.sceneJointReactions && previous->m_jointState && retained != oldWorld.joints.end()) {
                    const auto from = old->second * previous->m_reactionJointCount + retained->second.row;
                    const auto to = static_cast<uint32_t>(next) * scene.model.sceneJoints[0][0] + joint.row;
                    handoffSource.jointStateCopies.push_back({from, to});
                    if (from < previous->m_jointStates.size())
                        m_latestJointStates[to] = previous->m_jointStates[from];
                    if (2ull * from + 1 < previous->m_jointValues.size()) {
                        m_latestJointValues[2ull * to] = previous->m_jointValues[2ull * from];
                        m_latestJointValues[2ull * to + 1] = previous->m_jointValues[2ull * from + 1];
                    }
                }
                if (joint.worldAnchorOffset == NoModelIndex)
                    continue;
                const auto oldJoint = oldWorld.joints.find(id);
                if (oldJoint != oldWorld.joints.end() && oldJoint->second.worldAnchorOffset != NoModelIndex)
                    anchorCopies.push_back(
                        {old->second * previous->m_layout->jointParameterStride + oldJoint->second.worldAnchorOffset,
                         static_cast<uint32_t>(next) * layout->jointParameterStride + joint.worldAnchorOffset});
            }
            const auto *oldRuntime = predecessors[next].runtime;
            if (predecessors[next].stealTransientScratch && oldRuntime && oldRuntime->m_step &&
                !handoff.reusableScratchPorts) {
                handoff.reusableScratchPorts = oldRuntime->m_step->ReusableScratchPorts();
                if (worlds.size() == 1)
                    handoff.singleWorldAvbdColors = oldRuntime->m_step->FrozenSingleWorldAvbdColors();
            }
            if (!handoff.sharedConvexModel && scene.collision.sharedConvexData) {
                if (previous->m_convexModelBuffer &&
                    previous->m_sharedConvexSource == scene.collision.sharedConvexData) {
                    handoff.sharedConvexSource = scene.collision.sharedConvexData;
                    handoff.sharedConvexModel = previous->m_convexModelBuffer;
                } else if (oldRuntime && oldRuntime->m_step &&
                           oldRuntime->m_step->SharedConvexSource() == scene.collision.sharedConvexData) {
                    handoff.sharedConvexSource = scene.collision.sharedConvexData;
                    handoff.sharedConvexModel = oldRuntime->m_step->FrozenConvexModelBuffer();
                }
            }
            const auto &newWorld = layout->worlds[next];
            const auto oldWorldRow = old->second;
            const auto newWorldRow = static_cast<uint32_t>(next);
            bool checkedGeneralizedSource = false;
            const auto retainGeneralizedSource = [&] {
                if (checkedGeneralizedSource)
                    return;
                const auto &operation = oldRuntime->m_operation;
                if (oldRuntime->m_layout != previous->m_layout || !oldRuntime->m_step ||
                    !previous->FindAcceptedWorld(oldRuntime->m_acceptedWorlds[oldWorldRow].identity) ||
                    (operation && operation->integrate && operation->identities[oldWorldRow].fixedStepIndex != 0u))
                    throw std::logic_error("inxphygpu generalized handoff requires its accepted fixed state");
                checkedGeneralizedSource = true;
                if (!handoffSource.generalizedForces) {
                    handoffSource.generalizedPositions = oldRuntime->m_step->Positions()->Freeze();
                    handoffSource.generalizedVelocities = oldRuntime->m_step->Velocities()->Freeze();
                    handoffSource.generalizedForces = oldRuntime->m_step->AppliedForces()->Freeze();
                }
            };
            const bool hasGeneralizedState =
                oldRuntime && (!layout->reducedJoints.empty() || !newWorld.freeArticulationForces.empty());
            const auto appendGeneralized = [&](uint32_t row, uint32_t oldRow) {
                const auto &oldLayout = *previous->m_layout;
                const auto free = newWorld.freeArticulationForces.find(row);
                if (free != newWorld.freeArticulationForces.end()) {
                    const auto oldFree = oldWorld.freeArticulationForces.find(oldRow);
                    if (oldFree == oldWorld.freeArticulationForces.end())
                        return;
                    retainGeneralizedSource();
                    handoffSource.generalizedCopies.push_back(
                        {0u, 0u, 0u, oldWorldRow * oldLayout.velocityStride + oldFree->second,
                         newWorldRow * layout->velocityStride + free->second, 6u});
                    return;
                }
                if (layout->reducedJoints.empty() || oldLayout.reducedJoints.empty())
                    return;
                const auto &joint = layout->reducedJoints[row];
                const auto &oldJoint = oldLayout.reducedJoints[oldRow];
                if (joint.parent == 0u || oldJoint.parent == 0u || !joint.SameCoordinates(oldJoint))
                    return;
                const auto &parent = newWorld.bodies[joint.parent];
                const auto &oldParent = oldWorld.bodies[oldJoint.parent];
                const auto *parentTarget = parent.bodyTarget.GetComponent();
                if (parent.bodyId != oldParent.bodyId || parent.actor != oldParent.actor || !parentTarget ||
                    parentTarget != oldParent.bodyTarget.GetComponent())
                    return;
                retainGeneralizedSource();
                const bool ball = joint.type == ModelJointType::Ball;
                handoffSource.generalizedCopies.push_back(
                    {oldWorldRow * oldLayout.positionStride + oldJoint.positionOffset,
                     newWorldRow * layout->positionStride + joint.positionOffset, ball ? 4u : 1u,
                     oldWorldRow * oldLayout.velocityStride + oldJoint.velocityOffset,
                     newWorldRow * layout->velocityStride + joint.velocityOffset, ball ? 3u : 1u});
            };
            for (uint32_t row = 1; row < m_bodyCount; ++row) {
                const auto &body = layout->worlds[next].bodies[row];
                const uint32_t id = body.bodyId;
                if (id == UINT32_MAX)
                    continue;
                const auto oldRow = oldWorld.BodyRow(id);
                if (!oldRow || !body.actor.IsValid() || body.actor != oldWorld.bodies[*oldRow].actor ||
                    !SameBodyTarget(body.bodyTarget, oldWorld.bodies[*oldRow].bodyTarget))
                    continue;
                const auto oldDrive = previous->m_layout->drive[*oldRow];
                const auto newDrive = layout->drive[row];
                const bool changedDrive = oldDrive != newDrive;
                using Drive = InxPhyGpuSceneLayout::Drive;
                if (changedDrive && (newDrive == Drive::Static || oldDrive == Drive::Static ||
                                     dynamic_cast<const ArticulationBody *>(body.bodyTarget.GetComponent())))
                    continue;
                const bool edited = changedDrive || body.shapeRevision != oldWorld.bodies[*oldRow].shapeRevision;
                addresses[first + row] = {5 * (old->second * previous->bodiesPerWorld + *oldRow),
                                          (edited ? Handoff::ShapeEdited : 0u) |
                                              (changedDrive ? Handoff::MotionTypeChanged : 0u)};
                if (changedDrive)
                    continue;
                if (hasGeneralizedState && body.bodyTarget.GetComponent())
                    appendGeneralized(row, *oldRow);
                if (layout->motion[row].inverseMass != 0.0f &&
                    std::binary_search(previous->m_pendingWrenchRows.begin(), previous->m_pendingWrenchRows.end(),
                                       std::pair{old->second, *oldRow}))
                    m_pendingWrenchRows.emplace_back(static_cast<uint32_t>(next), row);
                if (const auto &priorTargets = previous->m_kinematicTargets) {
                    const auto pendingTarget = priorTargets->rows.find({old->second, *oldRow});
                    if (pendingTarget != priorTargets->rows.end() &&
                        layout->CanDrive(row, pendingTarget->second.move.temporaryStatic))
                        retainedKinematic.rows.emplace(std::pair{static_cast<uint32_t>(next), row},
                                                       pendingTarget->second);
                }
            }
            if (const auto &priorTargets = previous->m_kinematicTargets) {
                for (auto it = priorTargets->rows.lower_bound({old->second, 0});
                     it != priorTargets->rows.end() && it->first.first == old->second; ++it) {
                    const auto id = oldWorld.bodies[it->first.second].bodyId;
                    const auto row = layout->worlds[next].BodyRow(id);
                    if (!row || !retainedKinematic.rows.count({static_cast<uint32_t>(next), *row}))
                        m_reboundTargets[accepted.identity.worldId].push_back(it->second.targets);
                }
            }
        }
        if (!retainedKinematic.rows.empty())
            m_kinematicTargets = std::make_shared<InxPhyGpuSceneKinematicTargets>(std::move(retainedKinematic));
        std::sort(m_pendingWrenchRows.begin(), m_pendingWrenchRows.end());
    }
    InxPhyGpuScenePoseTargets poseTargets;
    for (uint32_t world = 0; world < worlds.size(); ++world) {
        const auto *previous = predecessor(world);
        const auto &source = worlds[world];
        const InxPhyGpuScenePoseTargets::World *priorTargets = nullptr;
        if (previous && previous->m_poseTargets) {
            const auto old = previous->m_layout->worldRows.find(source.worldId);
            if (old != previous->m_layout->worldRows.end() &&
                previous->worlds[old->second].identity.simulationEpoch == source.simulationEpoch)
                priorTargets = previous->m_poseTargets->worlds[old->second].get();
        }
        std::shared_ptr<InxPhyGpuScenePoseTargets::World> retained;
        for (const auto &registration : source.joints) {
            const auto &joint = layout->worlds[world].joints.at(registration.jointId);
            if (joint.poseTargetOffset == NoModelIndex)
                continue;
            std::optional<glm::quat> relative;
            if (registration.authoredPose) {
                relative = registration.authoredPose->relative;
            } else if (priorTargets) {
                const auto found = priorTargets->find(registration.jointId);
                if (found != priorTargets->end())
                    relative = found->second;
            }
            if (!relative)
                continue;
            if (!retained)
                retained = std::make_shared<InxPhyGpuScenePoseTargets::World>();
            retained->emplace(registration.jointId, *relative);
            handoff.poseTargets.push_back({world, joint.poseTargetOffset, PackPoseTarget(joint, *relative)});
        }
        if (retained) {
            if (poseTargets.worlds.empty())
                poseTargets.worlds.resize(worlds.size());
            poseTargets.worlds[world] = std::move(retained);
        }
    }
    if (!poseTargets.worlds.empty())
        m_poseTargets = std::make_shared<InxPhyGpuScenePoseTargets>(std::move(poseTargets));
    m_layout = std::move(layout);
    m_activeFixedInputs.assign(m_layout->worlds.size(), {timestep, {gravity[0], gravity[1], gravity[2]}});
    m_enabledWorlds.assign(m_layout->worlds.size(), 1u);
    m_enabledWorldCount = m_enabledWorlds.size();
    m_enrolledWorlds.assign(m_layout->worlds.size(), true);
    m_enrolledWorldCount = m_enrolledWorlds.size();
    const auto &config = EngineConfig::Get();
    if (!rayLayout.raysPerWorld)
        rayLayout = {1, true};
    const auto worldCount = static_cast<uint32_t>(m_layout->worlds.size());
    auto prepared =
        InxPhyGpuStep::Build(m_host, target, scene.model, worldCount, timestep, gravity, &scene.collision,
                             collisionCapacity, &solver, rayLayout, commandCapacity, contactReports, substeps, handoff,
                             {config.physicsTimeBeforeSleep, config.physicsPointVelocitySleepThreshold}, initialWorlds);
    if (!prepared.step)
        throw std::runtime_error("Could not allocate the inxphygpu scene world layout");
    m_step = std::move(prepared.step);
    if ((priorReportCount || addedBodies) && m_step->HasContactReports())
        m_step->SeedContactReadback(priorReportCount, addedBodies);
    if (m_step->JointState()) {
        InxPhyGpuFixedPublication initialReactions;
        initialReactions.m_layout = m_layout;
        initialReactions.m_reactionJointCount = m_step->ReactionJointCount();
        initialReactions.worlds = m_acceptedWorlds;
        initialReactions.DecodeJointReactions(m_latestJointStates, m_latestJointValues);
        m_latestJointReactions = std::move(initialReactions.m_jointReactions);
    }
    m_packet = std::move(prepared.initialize);
    // Queue the smaller pose initialization first. Solver compilation may take
    // seconds on the driver and is not a dependency of the initial publication.
    (void)m_packet->PreparePipelines();
    m_step->PrepareSceneFixedPipelines();
    const auto observe = [this] { Observe(); };
    m_source = m_work.AddSource({observe, observe, [this] { return Describe(); },
                                 [this](bool gpu, uint64_t token) {
                                     try {
                                         return Advance(gpu, token);
                                     } catch (...) {
                                         m_failure = std::current_exception();
                                         Retire();
                                         m_work.ReportProgress();
                                         return true;
                                     }
                                 }});
}

InxPhyGpuSceneRuntime::~InxPhyGpuSceneRuntime()
{
    Retire();
    m_work.RemoveSource(m_source);
}

std::optional<uint32_t> InxPhyGpuSceneRuntime::BodyRow(uint32_t world, uint32_t engineBody) const
{
    return m_layout->worlds.at(world).BodyRow(engineBody);
}

std::optional<InxPhyGpuFixedPublication> InxPhyGpuSceneRuntime::TakeInitial()
{
    return std::exchange(m_initialPublication, std::nullopt);
}

bool InxPhyGpuSceneRuntime::ResolveReusableFixedMembers(std::vector<FixedMember> &members,
                                                        uint32_t substeps) const noexcept
{
    // Leave vacant rows in place while at least half the allocation is in use.
    // The next layout handoff compacts a mostly vacant allocation on the device.
    if (m_projectStepFailed || m_enrolledWorldCount * 2 < m_enrolledWorlds.size() || Substeps() != substeps)
        return false;
    for (auto &member : members) {
        const auto row = m_layout->worldRows.find(member.identity.worldId);
        if (row == m_layout->worldRows.end() || !m_enrolledWorlds[row->second])
            return false;
        const auto &accepted = m_acceptedWorlds[row->second].identity;
        if (member.identity.simulationEpoch != accepted.simulationEpoch ||
            member.identity.fixedStepIndex <= accepted.fixedStepIndex)
            return false;
        member.row = row->second;
    }
    return true;
}

void InxPhyGpuSceneRuntime::AcceptTopology(uint64_t worldId)
{
    // Initialization can finish while the previous World still owns its controls.
    const auto rebound = m_reboundTargets.extract(worldId);
    if (rebound.empty())
        return;
    for (const auto &targets : rebound.mapped())
        for (size_t channel = 0; channel < targets.size(); ++channel)
            CompleteAuthoredTarget(targets[channel], static_cast<uint8_t>(1u << channel));
}

void InxPhyGpuSceneRuntime::WithdrawWorld(uint64_t worldId) noexcept
{
    m_reboundTargets.erase(worldId);
    const auto row = m_layout->worldRows.find(worldId);
    if (row != m_layout->worldRows.end() && m_enrolledWorlds[row->second]) {
        // A sealed batch can still refer to this row until its own receipt.
        m_enrolledWorlds[row->second] = false;
        --m_enrolledWorldCount;
    }
}

const std::vector<uint32_t> &InxPhyGpuSceneRuntime::FixedEnabledWorlds() const noexcept
{
    const auto &update = m_operation->enabledWorldUpdate;
    return update.empty() ? m_enabledWorlds : update;
}

uint32_t InxPhyGpuSceneRuntime::EnrolledRow(uint64_t worldId) const
{
    return m_layout->WorldRow(worldId);
}

std::shared_ptr<InxPhyGpuSceneRuntime>
InxPhyGpuSceneRuntime::Rebuild(const InxPhyGpuSceneSetup &setup, const InxPhyGpuFixedPublication &previous,
                               PhysicsFixedInputs input, uint32_t substeps, InxPhyGpuCollisionCapacity collision,
                               const InxPhyGpuContactSolver &solver,
                               const std::vector<rhi::ComputeBufferRead> &capacityState) const
{
    if (previous.m_layout != m_layout)
        throw std::invalid_argument("inxphygpu topology replacement requires its accepted publication");
    const bool capacityOnly = !capacityState.empty();
    const auto capacityWorld = capacityOnly ? EnrolledRow(setup.world.worldId) : 0u;
    if (capacityOnly && !previous.worlds.at(capacityWorld).CanRetryFromAcceptedState())
        throw std::invalid_argument("inxphygpu layout replacement requires a retryable rejection receipt");
    const auto grow = [](uint32_t capacity, uint64_t current, uint64_t count) {
        current = std::max(uint64_t{1}, current);
        const auto scaled = uint64_t{capacity} * std::max(current, count);
        const auto next = scaled / current + (scaled % current != 0);
        if (next > UINT32_MAX)
            throw std::length_error("inxphygpu scene capacity exceeds its device index range");
        return static_cast<uint32_t>(next);
    };
    const auto bodies = uint64_t{setup.model->model.dimensions.state[2]};
    const auto commandCapacity = grow(m_commandCapacity, m_capacityBodyRows, bodies);
    auto host = m_host;
    const bool canStealScratch = !capacityOnly && m_layout->worlds.size() == 1 && m_enrolledWorlds.size() == 1 &&
                                 !m_operation && !m_packet && !m_receipt;
    auto replacement = std::make_shared<InxPhyGpuSceneRuntime>(
        m_work, host, m_target, *setup.model, std::vector<InxPhyGpuRegisteredWorld>(1, setup.world), input.duration,
        ModelVector{input.gravity.x, input.gravity.y, input.gravity.z}, collision, solver, commandCapacity,
        m_contactReportsConfigured, substeps, m_rayLayout,
        std::vector<InxPhyGpuScenePredecessor>{{&previous, capacityOnly ? nullptr : this, canStealScratch}});
    replacement->m_capacityBodyRows = std::max(m_capacityBodyRows, bodies);
    if (capacityOnly) {
        const auto world = capacityWorld;
        const auto &accepted = previous.worlds.at(world).identity;
        const auto &source = m_layout->worlds[world];
        const auto &destination = replacement->m_layout->worlds.front();
        if (accepted.worldId != setup.world.worldId || setup.world.simulationEpoch != accepted.simulationEpoch ||
            m_bodyCount != replacement->m_bodyCount || !source.SameBodyRows(destination) ||
            source.joints.size() != destination.joints.size() ||
            m_layout->jointParameterStride != replacement->m_layout->jointParameterStride ||
            m_layout->drive != replacement->m_layout->drive)
            throw std::invalid_argument("inxphygpu capacity replacement cannot change its accepted topology");
        for (uint32_t row = 1; row < m_bodyCount; ++row) {
            const auto &before = source.bodies[row];
            if (before.bodyId == UINT32_MAX)
                continue;
            const auto &after = destination.bodies[row];
            if (before.actor != after.actor || before.shapeRevision != after.shapeRevision ||
                !SameBodyTarget(before.bodyTarget, after.bodyTarget) || before.surfaces.size() != after.surfaces.size())
                throw std::invalid_argument("inxphygpu capacity replacement cannot change its accepted actors");
        }
        for (const auto &[id, before] : source.joints) {
            const auto found = destination.joints.find(id);
            if (found == destination.joints.end())
                throw std::invalid_argument("inxphygpu capacity replacement cannot change its accepted joints");
            const auto &after = found->second;
            if (before.row != after.row || before.kind != after.kind || before.autoDistance != after.autoDistance ||
                before.parameterOffset != after.parameterOffset || before.dynamicEndpoints != after.dynamicEndpoints ||
                before.poseTargetOffset != after.poseTargetOffset ||
                before.worldAnchorOffset != after.worldAnchorOffset)
                throw std::invalid_argument("inxphygpu capacity replacement cannot change its accepted joint layout");
        }
        const auto &from = capacityState;
        const auto to = replacement->m_step->SnapshotRanges(0, true, m_step.get());
        if (from.size() != to.size())
            throw std::invalid_argument("inxphygpu capacity replacement changed persistent solver state");
        replacement->m_capacityHandoffCopies.reserve(from.size());
        for (size_t i = 0; i < from.size(); ++i) {
            if (!from[i].buffer || !from[i].buffer->IsFrozen() || from[i].byteSize != to[i].byteSize)
                throw std::invalid_argument("inxphygpu capacity replacement changed persistent solver state size");
            replacement->m_capacityHandoffCopies.push_back(
                {from[i].buffer, to[i].buffer, {from[i].offset, to[i].offset, from[i].byteSize}});
        }
        // Capacity growth continues the accepted device state. In particular,
        // authored pose seeds must not replace a target already updated on device.
        replacement->m_poseTargets.reset();
        if (previous.m_poseTargets && previous.m_poseTargets->worlds[world]) {
            auto targets = std::make_shared<InxPhyGpuScenePoseTargets>();
            targets->worlds.push_back(previous.m_poseTargets->worlds[world]);
            replacement->m_poseTargets = std::move(targets);
        }
        // A storage replacement neither cancels nor completes authored movement.
        // The unchanged topology retained its pending channels in the constructor.
        if (!replacement->m_reboundTargets.empty())
            throw std::invalid_argument("inxphygpu capacity replacement cannot rebind authored target channels");
    }
    return replacement;
}

uint32_t InxPhyGpuSceneRuntime::ResidentFixedTickLimit(uint32_t requested, float fixedDuration) const noexcept
{
    // Device timings size a queue grant. A resident window also has to fit
    // queue delay and the host's observation of that submission.
    const auto tickCost = (std::max)(m_fixedGpuNanoseconds, m_fixedWallNanoseconds);
    if (requested <= 1 || !tickCost)
        return 1;
    constexpr auto gpu = FrameWorkResource::Gpu;
    auto window = m_work.ResourceRemaining(gpu);
    // Required foreground service and the first indivisible GPU grant may
    // batch ticks up to the fixed interval (or remaining allowance if larger).
    if ((window != 0 && m_work.ResourceState(gpu).admitted == 0) || m_work.IsRequiredService()) {
        const auto interval = static_cast<uint64_t>(static_cast<double>(fixedDuration) * 1'000'000'000.0);
        window = (std::max)(window, interval);
    }
    return static_cast<uint32_t>(std::clamp<uint64_t>(window / tickCost, 1, requested));
}

bool InxPhyGpuSceneRuntime::CanSkipQuiescentFixed(ContactStreamIdentity identity,
                                                  PhysicsFixedInputs input) const noexcept
{
    if (m_projectStepFailed || m_quiescentStreak < 2 || m_enrolledWorldCount != 1 || m_enabledWorldCount != 1 ||
        !m_step || !m_step->SupportsQuiescentFixedSkip() || m_poseTargets || m_kinematicTargets ||
        !m_pendingWrenchRows.empty())
        return false;
    const auto found = m_layout->worldRows.find(identity.worldId);
    if (found == m_layout->worldRows.end())
        return false;
    const auto row = found->second;
    if (!m_enrolledWorlds[row] || m_enabledWorlds[row] == 0u || m_acceptedWorlds[row].clockOnDevice)
        return false;
    const auto &accepted = m_acceptedWorlds[row].identity;
    if (identity.simulationEpoch != accepted.simulationEpoch || identity.fixedStepIndex <= accepted.fixedStepIndex)
        return false;
    const auto &active = m_activeFixedInputs[row];
    return active.duration == input.duration && active.gravity == input.gravity;
}

void InxPhyGpuSceneRuntime::BeginFixed(const std::vector<FixedMember> &members,
                                       const std::vector<PhysicsSceneBodyCommand> &commands, bool host,
                                       bool captureContacts, const std::vector<InxPhyGpuSceneJointUpdate> &jointUpdates,
                                       FixedOutputPreparation prepareOutput,
                                       const std::vector<InxPhyGpuSceneImpulseBatch> &deviceImpulses,
                                       const std::vector<InxPhyGpuSceneParticipants> &participants, uint32_t fixedTicks,
                                       bool recordConstraints)
{
    if (m_projectStepFailed)
        throw std::logic_error("inxphygpu must restart the scene after a rejected project physics step");
    if (captureContacts && !m_contactReportsConfigured)
        throw std::logic_error("inxphygpu scene was prepared without contact report storage");
    const auto &worlds = m_layout->worlds;
    if (members.empty())
        throw std::invalid_argument(
            "inxphygpu fixed step requires the next identities and inputs of its active worlds");
    Operation operation{std::vector<ContactStreamIdentity>(worlds.size()), {}, {}, host, captureContacts, {}, true, {}};
    bool selectionChanged = members.size() != m_enabledWorldCount;
    for (const auto &member : members) {
        const auto row = member.row;
        const auto &accepted = m_acceptedWorlds.at(row).identity;
        if (member.identity.worldId != accepted.worldId ||
            member.identity.simulationEpoch != accepted.simulationEpoch ||
            member.identity.fixedStepIndex <= accepted.fixedStepIndex)
            throw std::invalid_argument("inxphygpu fixed step requires the next identity of its admitted world");
        if (operation.identities[row].fixedStepIndex != 0)
            throw std::invalid_argument("inxphygpu fixed step cannot admit a world twice");
        operation.identities[row] = member.identity;
        selectionChanged |= m_enabledWorlds[row] == 0u;
        const auto &previous = m_activeFixedInputs[row];
        const bool duration = previous.duration != member.input.duration;
        const bool gravity = previous.gravity != member.input.gravity;
        if (duration || gravity)
            operation.fixedInputs.push_back({row, member.input, duration, gravity});
        operation.requiresContactStep |= member.contacts.RequiresEveryFixedTick();
    }
    if (selectionChanged) {
        operation.enabledWorldUpdate.resize(worlds.size());
        for (const auto &member : members)
            operation.enabledWorldUpdate[member.row] = 1u;
    }
    const auto &enabled = selectionChanged ? operation.enabledWorldUpdate : m_enabledWorlds;
    auto &inputs = operation.fixedInputs;
    std::sort(inputs.begin(), inputs.end(), [](const auto &a, const auto &b) { return a.world < b.world; });
    operation.fixedTicks = fixedTicks;
    operation.recordConstraints = recordConstraints;
    operation.activeWorlds = static_cast<uint32_t>(members.size());
    operation.prepareFixedOutput = std::move(prepareOutput);
    auto &actions = operation.commands;
    if (m_kinematicTargets)
        for (const auto &[key, target] : m_kinematicTargets->rows) {
            const auto [world, body] = key;
            if (enabled[world])
                EncodeBodyCommand(world, {worlds[world].bodies[body].bodyId, target.move}, actions);
        }
    EncodeSceneBodyCommands(commands, operation);
    if (!m_pendingWrenchRows.empty()) {
        auto uncovered = std::set(m_pendingWrenchRows.begin(), m_pendingWrenchRows.end());
        for (const auto &action : actions)
            uncovered.erase({action.world, action.body});
        for (const auto &[world, body] : uncovered)
            if (enabled[world])
                actions.push_back({world, body, InxPhyGpuBodyCommandKind::ApplyPendingWrench});
    }
    std::shared_ptr<InxPhyGpuScenePoseTargets> poses;
    EncodeJointUpdates(jointUpdates, operation.jointUpdates, poses);
    operation.poseTargets = std::move(poses);
    m_layout->AppendQueuedImpulses(deviceImpulses, operation.projectStages);
    EncodeFixedParticipants(operation, participants);

    const uint32_t filterWords = captureContacts ? m_step->ContactReportFilterWordsPerWorld() : 0u;
    if (!captureContacts) {
        m_stationaryReportPrimed.assign(worlds.size(), false);
    } else if (filterWords != 0u) {
        if (m_activeReportFilters.size() != worlds.size()) {
            std::vector<uint32_t> defaultFilter(filterWords, 0xFFFFFFFFu);
            defaultFilter[0] = 0u;
            m_activeReportFilters.assign(worlds.size(), defaultFilter);
        }
        if (m_stationaryReportPrimed.size() != worlds.size())
            m_stationaryReportPrimed.assign(worlds.size(), false);
        operation.activeStationarySkip.assign(worlds.size(), false);
        operation.canPrimeStationaryReports = m_step->ContactReportStationaryWordsPerWorld() != 0u &&
                                              operation.commands.empty() && operation.jointUpdates.empty() &&
                                              operation.projectStages.empty() && !m_kinematicTargets &&
                                              !operation.kinematicTargets;
        const bool allowSkipNow = operation.canPrimeStationaryReports && fixedTicks == 1u;
        constexpr uint8_t collisionBits = CollisionEnterInterest | CollisionStayInterest | CollisionExitInterest;
        constexpr uint8_t triggerBits = TriggerEnterInterest | TriggerStayInterest | TriggerExitInterest;
        for (const auto &member : members) {
            const auto row = member.row;
            const auto &policy = member.contacts;
            const uint32_t basePairBits =
                ((policy.events || policy.impulses) ? 1u : 0u) | ((policy.events && policy.triggers) ? 2u : 0u);
            std::vector<uint32_t> words(filterWords, basePairBits * 0x55555555u);
            words[0] = policy.impulses
                           ? 0u
                           : (policy.events ? ContactReportFilterEventWitness : ContactReportFilterWitnessOnly);
            if (basePairBits != 3u && policy.HasReceivers()) {
                const auto &worldRowLayout = worlds[row];
                for (const auto &entry : policy.surfaces) {
                    const auto *found = worldRowLayout.FindSurfaceRange(entry.surface.first);
                    if (!found || found->generation != entry.surface.second)
                        continue;
                    const uint8_t mask = entry.combinedMask;
                    const uint32_t bits =
                        ((mask & collisionBits) != 0 ? 1u : 0u) | ((mask & triggerBits) != 0 ? 2u : 0u);
                    if ((bits & ~basePairBits) == 0u)
                        continue;
                    for (uint32_t g = found->first; g < found->second; ++g)
                        words[1u + (g >> 4u)] |= bits << ((g & 15u) * 2u);
                }
            }
            const auto &activeFilter = m_activeReportFilters[row];
            bool receiverFilterChanged = activeFilter.size() != words.size() ||
                                         (activeFilter[0] & ~ContactReportFilterSkipStationary) != words[0];
            if (!receiverFilterChanged) {
                for (size_t w = 1; w < words.size(); ++w) {
                    if (activeFilter[w] != words[w]) {
                        receiverFilterChanged = true;
                        break;
                    }
                }
            }
            if (receiverFilterChanged)
                m_stationaryReportPrimed[row] = false;
            if (allowSkipNow && !policy.RequiresEveryFixedTick() && m_stationaryReportPrimed[row]) {
                words[0] |= ContactReportFilterSkipStationary;
                operation.activeStationarySkip[row] = true;
            }
            if (m_activeReportFilters[row] != words)
                operation.reportFilterUpdates.emplace_back(row, std::move(words));
        }
    }
    BeginOperation(std::move(operation));
}

void InxPhyGpuSceneRuntime::EncodeFixedParticipants(Operation &operation,
                                                    const std::vector<InxPhyGpuSceneParticipants> &groups) const
{
    using Stage = PhysicsParticipantStage;
    constexpr std::array phases{Stage::Predict, Stage::Prepare, Stage::Exchange, Stage::Accept};
    const auto substeps = m_step->Substeps();
    const auto &inputs = operation.fixedInputs;
    for (const auto &group : groups) {
        const auto world = m_layout->WorldRow(group.worldId);
        const auto before = operation.projectStages.size();
        const auto input = std::lower_bound(inputs.begin(), inputs.end(), world,
                                            [](const auto &entry, uint32_t row) { return entry.world < row; });
        const auto fixed =
            (input != inputs.end() && input->world == world ? input->value : m_activeFixedInputs[world]).duration;
        for (const auto &entry : group.owners) {
            const auto owner = entry.lock();
            if (!owner)
                continue;
            const auto prefix = owner->CapturePrefix();
            const auto metadataKernel = prefix.deviceMetadata ? m_step->GetMaskedRestoreKernel() : nullptr;
            if (!prefix.stages && prefix.controls.empty() && !prefix.deviceMetadata)
                continue;
            const auto bodies = m_layout->worlds[world].ResolveExchangeBodies(prefix.rigidBodyIds);
            for (uint32_t substep = 0; substep < substeps; ++substep) {
                // Project exchange is the outer coupling pass; the native contact solver owns its iterations.
                const PhysicsParticipantStageInputs timing{
                    {fixed / static_cast<float>(substeps), fixed}, substep, substeps, 0, 1};
                for (const auto phase : phases) {
                    const bool controls =
                        phase == Stage::Predict && substep == 0 && (!prefix.controls.empty() || prefix.deviceMetadata);
                    if (!(prefix.stages & PhysicsParticipantStageBit(phase)) && !controls)
                        continue;
                    const auto slot = substep * static_cast<uint32_t>(phases.size()) + static_cast<uint32_t>(phase);
                    InxPhyGpuFixedStageWork stage{substep, phase};
                    std::optional<PhysicsParticipant::PreparedStage> prepared;
                    if (phase == Stage::Exchange && !bodies.empty()) {
                        auto exchange = owner->PrepareDeviceRigidExchange(timing, prefix, slot, metadataKernel);
                        if (exchange) {
                            stage.bodies =
                                InxPhyGpuDeviceBodyExchange{world, bodies, {exchange->motion}, {exchange->impulses}};
                            prepared = std::move(exchange->work);
                        }
                    } else {
                        prepared = owner->PrepareGpuStage(phase, timing, prefix, slot, metadataKernel);
                    }
                    if (!prepared || !m_host.SharesServicesWith(*prepared->host))
                        throw std::runtime_error("inxphygpu could not prepare a project physics stage on its device");
                    stage.updates = std::move(prepared->updates);
                    stage.dispatches = std::move(prepared->dispatches);
                    if (stage.updates.empty() && stage.dispatches.empty())
                        continue;
                    operation.projectStages.push_back(std::move(stage));
                    if (prepared->accepted)
                        operation.acceptProjectStages.push_back(std::move(prepared->accepted));
                    if (controls)
                        operation.acceptProjectStages.push_back(
                            [owner, pending = prefix.controls] { owner->AcceptControls(pending); });
                }
            }
        }
        if (operation.projectStages.size() != before)
            operation.projectWorlds.push_back(world);
    }
}

void InxPhyGpuSceneRuntime::EncodeJointUpdates(const std::vector<InxPhyGpuSceneJointUpdate> &jointUpdates,
                                               std::vector<InxPhyGpuJointParameterUpdate> &updates,
                                               std::shared_ptr<InxPhyGpuScenePoseTargets> &poses) const
{
    if (jointUpdates.empty())
        return;
    const auto &worlds = m_layout->worlds;
    updates.reserve(jointUpdates.size());
    std::map<std::pair<uint32_t, uint64_t>, std::optional<glm::quat>> poseChanges;
    for (const auto &update : jointUpdates) {
        const auto world = m_layout->WorldRow(update.worldId);
        if (const auto *drive = std::get_if<InxPhyGpuArticulationDrive>(&update.value)) {
            const auto row = worlds[world].BodyRow(static_cast<uint32_t>(update.jointId));
            if (!row || m_layout->articulationDriveOffsets.empty() ||
                m_layout->articulationDriveOffsets[*row] == NoModelIndex)
                throw std::invalid_argument("inxphygpu articulation drive requires an enrolled reduced joint");
            updates.push_back({world, m_layout->articulationDriveOffsets[*row], drive->Pack(), {*row, NoModelIndex}});
            continue;
        }
        const auto &joints = worlds[world].joints;
        const auto binding = joints.find(update.jointId);
        if (binding == joints.end())
            throw std::invalid_argument("inxphygpu joint update requires an enrolled joint in the selected world");
        const auto &joint = binding->second;
        const auto append = [&](uint32_t offset, const auto &value) {
            updates.push_back({world, offset, value, joint.dynamicEndpoints});
        };
        if (const auto *limits = std::get_if<InxPhyGpuJointLimits>(&update.value)) {
            const auto minimum = limits->minimum, maximum = limits->maximum;
            const bool axial = joint.kind == InxPhyGpuSceneJointKind::Hinge ||
                               joint.kind == InxPhyGpuSceneJointKind::Slider ||
                               joint.kind == InxPhyGpuSceneJointKind::Distance;
            if (!std::isfinite(minimum) || !std::isfinite(maximum) || minimum > maximum || !axial ||
                (joint.kind == InxPhyGpuSceneJointKind::Slider && (minimum > 0.0f || maximum < 0.0f)) ||
                (joint.kind == InxPhyGpuSceneJointKind::Distance &&
                 (joint.autoDistance || !limits->enabled || minimum < 0.0f)))
                throw std::invalid_argument(
                    "inxphygpu joint limits must match the enrolled constraint and its authored mode");
            append(joint.parameterOffset, limits->Pack());
        } else if (const auto *drive = std::get_if<InxPhyGpuHingeDrive>(&update.value)) {
            if (joint.kind != InxPhyGpuSceneJointKind::Hinge)
                throw std::invalid_argument("inxphygpu hinge drive requires an enrolled hinge");
            append(joint.parameterOffset + 1, drive->Pack());
        } else if (const auto *spring = std::get_if<InxPhyGpuDistanceSpring>(&update.value)) {
            if (joint.kind != InxPhyGpuSceneJointKind::Distance || !std::isfinite(spring->stiffness) ||
                !std::isfinite(spring->damping) || spring->stiffness < 0.0f || spring->damping < 0.0f)
                throw std::invalid_argument(
                    "inxphygpu distance spring requires finite nonnegative coefficients on a distance joint");
            append(joint.parameterOffset + 1, *spring);
        } else if (const auto *six = std::get_if<ModelSixDOFControls>(&update.value)) {
            if (joint.kind != InxPhyGpuSceneJointKind::SixDOF)
                throw std::invalid_argument("inxphygpu six-axis parameters require an enrolled SixDOF joint");
            append(joint.parameterOffset, *six);
        } else if (const auto *pose = std::get_if<InxPhyGpuJointPoseTarget>(&update.value)) {
            if (joint.poseTargetOffset == NoModelIndex)
                throw std::invalid_argument("inxphygpu pose drive requires a hinge, swing-twist or SixDOF joint");
            auto relative = pose->relative;
            if (relative) {
                const auto squared = glm::dot(*relative, *relative);
                if (!std::isfinite(squared) || squared <= 0.0f)
                    throw std::invalid_argument("inxphygpu pose target requires a finite nonzero rotation");
                *relative = *relative / std::sqrt(squared);
            }
            poseChanges[{world, update.jointId}] = relative;
        } else {
            if (joint.kind != InxPhyGpuSceneJointKind::SwingTwist)
                throw std::invalid_argument("inxphygpu swing-twist parameters require an enrolled swing-twist joint");
            constexpr uint32_t targetOffset = sizeof(ModelSwingTwistControls) / sizeof(ModelWords);
            if (const auto *parameters = std::get_if<InxPhyGpuSwingTwistParameters>(&update.value)) {
                append(joint.parameterOffset, parameters->controls);
                append(joint.parameterOffset + targetOffset, parameters->targets.Pack());
            } else {
                append(joint.parameterOffset + targetOffset, std::get<InxPhyGpuSwingTwistTargets>(update.value).Pack());
            }
        }
    }
    // Fold repeated animation writes before touching the resident parameters or waking a body.
    std::shared_ptr<InxPhyGpuScenePoseTargets::World> changedWorld;
    uint32_t changedRow = NoModelIndex;
    for (const auto &[key, relative] : poseChanges) {
        const auto &[world, id] = key;
        const auto prior = m_poseTargets ? m_poseTargets->worlds[world].get() : nullptr;
        const auto old = prior ? prior->find(id) : InxPhyGpuScenePoseTargets::World::const_iterator{};
        const bool wasDriven = prior && old != prior->end();
        if (relative ? wasDriven && (*relative == old->second || *relative == -old->second) : !wasDriven)
            continue;
        if (!poses) {
            poses = std::make_shared<InxPhyGpuScenePoseTargets>();
            poses->worlds = m_poseTargets
                                ? m_poseTargets->worlds
                                : std::vector<std::shared_ptr<const InxPhyGpuScenePoseTargets::World>>(worlds.size());
        }
        if (changedRow != world) {
            changedRow = world;
            changedWorld = prior ? std::make_shared<InxPhyGpuScenePoseTargets::World>(*prior)
                                 : std::make_shared<InxPhyGpuScenePoseTargets::World>();
            poses->worlds[world] = changedWorld;
        }
        const auto &joint = worlds[world].joints.at(id);
        if (relative)
            changedWorld->insert_or_assign(id, *relative);
        else
            changedWorld->erase(id);
        updates.push_back({world, joint.poseTargetOffset, relative ? PackPoseTarget(joint, *relative) : ModelWords{},
                           joint.dynamicEndpoints});
    }
}

void InxPhyGpuSceneRuntime::BeginEdits(const std::vector<PhysicsSceneBodyCommand> &commands,
                                       const std::vector<InxPhyGpuSceneJointUpdate> &jointUpdates,
                                       PublicationConsumer consumer,
                                       const std::vector<InxPhyGpuSceneImpulseBatch> &deviceImpulses)
{
    if (commands.empty() && jointUpdates.empty() && deviceImpulses.empty() && !consumer)
        throw std::invalid_argument("inxphygpu scene edit requires commands or a publication consumer");
    m_stationaryReportPrimed.assign(m_layout->worlds.size(), false);
    Operation operation{{}, {}, {}, false, false, std::move(consumer), false, {}};
    EncodeSceneBodyCommands(commands, operation);
    using Kind = InxPhyGpuBodyCommandKind;
    std::set pending(m_pendingWrenchRows.begin(), m_pendingWrenchRows.end());
    for (const auto &edit : operation.commands) {
        if (edit.kind == Kind::ResetMotion || edit.kind == Kind::Sleep)
            pending.erase({edit.world, edit.body});
        else if (edit.kind >= Kind::Force && edit.kind <= Kind::ForceAtPosition && static_cast<uint32_t>(edit.mode) < 2)
            pending.emplace(edit.world, edit.body);
    }
    operation.pendingWrenchRows.assign(pending.begin(), pending.end());
    std::shared_ptr<InxPhyGpuScenePoseTargets> poses;
    EncodeJointUpdates(jointUpdates, operation.jointUpdates, poses);
    operation.poseTargets = std::move(poses);
    m_layout->AppendQueuedImpulses(deviceImpulses, operation.projectStages);
    BeginOperation(std::move(operation));
}

void InxPhyGpuSceneRuntime::EncodeSceneBodyCommands(const std::vector<PhysicsSceneBodyCommand> &commands,
                                                    Operation &operation) const
{
    std::shared_ptr<InxPhyGpuSceneKinematicTargets> nextTargets;
    const auto editTargets = [&]() -> InxPhyGpuSceneKinematicTargets & {
        if (!nextTargets)
            nextTargets = m_kinematicTargets ? std::make_shared<InxPhyGpuSceneKinematicTargets>(*m_kinematicTargets)
                                             : std::make_shared<InxPhyGpuSceneKinematicTargets>();
        return *nextTargets;
    };
    const auto release = [&](uint32_t world, const PhysicsTargetSource &source, size_t channel) {
        if (source)
            operation.targetCompletions.push_back({world, source, static_cast<uint8_t>(1u << channel)});
    };
    auto &edits = operation.commands;
    edits.reserve(edits.size() + commands.size());
    for (const auto &entry : commands) {
        const auto world = m_layout->WorldRow(entry.worldId);
        const auto &command = entry.command;
        const auto &layout = m_layout->worlds[world];
        const auto body = layout.BodyRow(command.bodyId);
        const auto *target = std::get_if<PhysicsBodyCommand::KinematicMove>(&command.operation);
        // Authoring can remove a body or change its motion type after a command
        // was queued. Resolve controls against the layout that will consume them.
        if (!body || (target && !m_layout->CanDrive(*body, target->temporaryStatic))) {
            if (const auto *author = entry.target.Get())
                operation.targetCompletions.push_back({world, entry.target, author->channels});
            continue;
        }
        const auto drive = m_layout->drive[*body];
        if ((drive != InxPhyGpuSceneLayout::Drive::None &&
             (std::holds_alternative<PhysicsBodyCommand::Force>(command.operation) ||
              std::holds_alternative<PhysicsBodyCommand::GravityFactor>(command.operation))) ||
            (drive == InxPhyGpuSceneLayout::Drive::Static && !target &&
             !std::holds_alternative<PhysicsBodyCommand::Pose>(command.operation)))
            continue;
        const std::pair key{world, *body};
        if (target) {
            if (!target->position && !target->rotation)
                continue;
            if (!std::isfinite(target->duration) || target->duration <= 0.0f || !std::isfinite(target->maxSpeed) ||
                target->maxSpeed < 0.0f)
                throw std::invalid_argument(
                    "Physics movement requires a positive duration and nonnegative speed limit");
            auto &held = editTargets().rows[key];
            const uint8_t channels = (target->position ? 1u : 0u) | (target->rotation ? 2u : 0u);
            if (const auto *author = entry.target.Get()) {
                const auto *component = layout.bodies[*body].bodyTarget.GetComponent();
                const auto *object = component ? component->GetGameObject() : nullptr;
                if (author->bodyId != command.bodyId || author->channels != channels || !object ||
                    author->rigidbody.GetComponent() != component ||
                    author->ownerTransform.GetComponent() != object->GetTransform())
                    throw std::invalid_argument("inxphygpu author target does not match the enrolled body channels");
            }
            for (size_t channel = 0; channel < held.targets.size(); ++channel)
                if ((channels & (1u << channel)) && held.targets[channel] != entry.target) {
                    release(world, held.targets[channel], channel);
                    held.targets[channel] = entry.target;
                }
            if (target->position)
                held.move.position = target->position;
            if (target->rotation)
                held.move.rotation = target->rotation;
            held.move.duration = target->duration;
            held.move.maxSpeed = target->maxSpeed;
            held.move.temporaryStatic = target->temporaryStatic;
            if (operation.integrate)
                EncodeBodyCommand(world, command, edits);
            continue;
        }
        const auto *pose = std::get_if<PhysicsBodyCommand::Pose>(&command.operation);
        const auto *velocity = std::get_if<PhysicsBodyCommand::Velocity>(&command.operation);
        const auto *activity = std::get_if<PhysicsBodyCommand::Activity>(&command.operation);
        if ((pose && pose->cancelDrive && (pose->position || pose->rotation)) ||
            std::holds_alternative<PhysicsBodyCommand::ResetMotion>(command.operation) ||
            (velocity && (velocity->linear || velocity->angular) && m_layout->CanDrive(*body, false)) ||
            (activity && !activity->awake)) {
            const auto *prior = nextTargets ? nextTargets.get() : m_kinematicTargets.get();
            if (prior) {
                const auto found = prior->rows.find(key);
                if (found != prior->rows.end()) {
                    for (size_t channel = 0; channel < found->second.targets.size(); ++channel)
                        release(world, found->second.targets[channel], channel);
                    editTargets().rows.erase(key);
                }
            }
        }
        EncodeBodyCommand(world, command, edits);
    }
    operation.kinematicTargets =
        nextTargets ? (nextTargets->rows.empty() ? nullptr : std::move(nextTargets)) : m_kinematicTargets;
}

void InxPhyGpuSceneRuntime::EncodeBodyCommand(uint32_t world, const PhysicsBodyCommand &command,
                                              std::vector<InxPhyGpuBodyCommand> &out) const
{
    const auto row = m_layout->worlds[world].BodyRow(command.bodyId);
    if (!row)
        throw std::invalid_argument("inxphygpu scene command requires an accepted body in the selected world");
    const auto vector = [](const glm::vec3 &v) -> ModelVector { return {v.x, v.y, v.z, 0.0f}; };
    const auto rotation = [](const glm::quat &q) -> ModelVector { return {q.w, q.x, q.y, q.z}; };
    using Kind = InxPhyGpuBodyCommandKind;
    const auto append = [&](Kind kind, ModelVector value = {}, ForceMode mode = {},
                            ModelVector point = {}) -> InxPhyGpuBodyCommand & {
        return out.emplace_back(InxPhyGpuBodyCommand{world, *row, kind, mode, value, point});
    };
    if (const auto *pose = std::get_if<PhysicsBodyCommand::Pose>(&command.operation)) {
        const auto flags =
            pose->cancelDrive ? InxPhyGpuPoseCommandFlags::None : InxPhyGpuPoseCommandFlags::PreserveDrive;
        if (pose->position)
            append(Kind::SetPosition, vector(*pose->position)).poseFlags = flags;
        if (pose->rotation)
            append(Kind::SetRotation, rotation(*pose->rotation)).poseFlags = flags;
    } else if (const auto *velocity = std::get_if<PhysicsBodyCommand::Velocity>(&command.operation)) {
        if (velocity->linear)
            append(Kind::SetLinearVelocity, vector(*velocity->linear));
        if (velocity->angular)
            append(Kind::SetAngularVelocity, vector(*velocity->angular));
    } else if (const auto *force = std::get_if<PhysicsBodyCommand::Force>(&command.operation)) {
        constexpr std::array<Kind, 3> kinds{Kind::Force, Kind::Torque, Kind::ForceAtPosition};
        append(kinds[static_cast<size_t>(force->kind)], vector(force->value), force->mode, vector(force->point));
    } else if (const auto *move = std::get_if<PhysicsBodyCommand::KinematicMove>(&command.operation)) {
        const ModelVector timing{move->duration, move->maxSpeed};
        const auto flags =
            move->temporaryStatic ? InxPhyGpuPoseCommandFlags::TemporaryStatic : InxPhyGpuPoseCommandFlags::None;
        if (move->position)
            append(Kind::MovePosition, vector(*move->position), {}, timing).poseFlags = flags;
        if (move->rotation)
            append(Kind::MoveRotation, rotation(*move->rotation), {}, timing).poseFlags = flags;
    } else if (const auto *activity = std::get_if<PhysicsBodyCommand::Activity>(&command.operation)) {
        append(activity->awake ? Kind::Wake : Kind::Sleep);
    } else if (const auto *gravity = std::get_if<PhysicsBodyCommand::GravityFactor>(&command.operation)) {
        append(Kind::SetGravityFactor, {gravity->factor, 0.0f, 0.0f, 0.0f});
    } else {
        const auto &reset = std::get<PhysicsBodyCommand::ResetMotion>(command.operation);
        append(Kind::ResetMotion);
        append(Kind::SetPosition, vector(reset.position));
        append(Kind::SetRotation, rotation(reset.rotation));
        append(Kind::SetLinearVelocity, vector(reset.linear));
        append(Kind::SetAngularVelocity, vector(reset.angular));
    }
}

void InxPhyGpuSceneRuntime::BeginOperation(Operation operation)
{
    if (m_retiring || m_operation || m_publication)
        throw std::logic_error("inxphygpu scene still owns a physics operation");
    if (m_restoredJointSnapshot) {
        RememberRestoredJointState(*m_restoredJointSnapshot);
        m_restoredJointSnapshot.reset();
    }
    m_initialPublication.reset();
    m_operation.emplace(std::move(operation));
    ++m_generation;
    m_work.Wake(m_source);
}

std::optional<InxPhyGpuFixedPublication> InxPhyGpuSceneRuntime::TakePublication()
{
    return std::exchange(m_publication, std::nullopt);
}

bool InxPhyGpuSceneRuntime::FixedMotionRequest::operator==(const FixedMotionRequest &other) const
{
    return worldId == other.worldId && std::equal(selections.begin(), selections.end(), other.selections.begin(),
                                                  other.selections.end(), [](const auto &a, const auto &b) {
                                                      return a == b ||
                                                             (a->fields == b->fields && a->bodies == b->bodies);
                                                  });
}

struct InxPhyGpuSceneRuntime::FixedMotionPlan
{
    struct Range
    {
        uint32_t world;
        size_t first, count;
    };
    std::vector<FixedMotionRequest> requests;
    std::vector<Range> ranges;
    std::vector<rhi::ComputeBufferUpdate> uploads;
    std::vector<rhi::ComputeDispatchDesc> dispatches;
    std::vector<rhi::ComputeBufferRead> reads;
    PhysicsGpuMotionRead motion;
    PhysicsStateFields fields = PhysicsStateFields::None;
    // Only the active fixed operation borrows these words. Publications own their decoded rows.
    mutable std::vector<PhysicsGpuMotionRead::Word> readbackScratch;
};

void InxPhyGpuSceneRuntime::AppendFixedMotion(FixedOutput &output, const InxPhyGpuBodyPoseRows &poses,
                                              std::vector<FixedMotionRequest> requests,
                                              const PhysicsGpuRenderPoses &program)
{
    if (!m_fixedMotionPlan || m_fixedMotionPlan->requests != requests) {
        auto plan = std::make_shared<FixedMotionPlan>();
        plan->requests = std::move(requests);
        plan->ranges.reserve(plan->requests.size());
        std::vector<PhysicsGpuMotionBinding> selected;
        uint32_t mask = 0;
        for (const auto &request : plan->requests) {
            const auto first = selected.size();
            for (const auto &selection : request.selections) {
                const auto start = selected.size();
                for (const auto id : selection->bodies)
                    if (auto motion = poses.FindMotion(request.worldId, id))
                        selected.push_back(*motion);
                if (selected.size() != start)
                    mask |= static_cast<uint32_t>(selection->fields);
            }
            if (request.selections.size() > 1) {
                const auto head = selected.begin() + first;
                std::sort(head, selected.end(), [](const auto &a, const auto &b) { return a.pose.id < b.pose.id; });
                selected.erase(std::unique(head, selected.end(),
                                           [](const auto &a, const auto &b) { return a.pose.id == b.pose.id; }),
                               selected.end());
            }
            if (selected.size() != first)
                plan->ranges.push_back({m_layout->WorldRow(request.worldId), first, selected.size() - first});
        }
        if (!selected.empty()) {
            plan->fields = static_cast<PhysicsStateFields>(mask);
            plan->motion =
                PhysicsGpuMotionRead::Append(poses.source, std::move(selected), plan->fields, false, &program,
                                             plan->uploads, plan->dispatches, plan->reads, m_step->FixedStatus());
        }
        m_fixedMotionPlan = std::move(plan);
    }
    const auto &plan = m_fixedMotionPlan;
    if (plan->motion.Empty())
        return;
    // The runtime owns this model and its stable body-state buffer. Per-step staging
    // and completion receipts still belong to the submitted packet.
    for (const auto &upload : plan->uploads)
        if (!upload.buffer->HasInitializedRange(upload.offset, upload.data.size()))
            output.uploads.push_back(upload);
    output.dispatches.insert(output.dispatches.end(), plan->dispatches.begin(), plan->dispatches.end());
    output.reads.insert(output.reads.end(), plan->reads.begin(), plan->reads.end());
    output.motion = plan;
}

struct InxPhyGpuSceneRuntime::FixedJointPlan
{
    struct Range
    {
        uint32_t world;
        size_t first, count;
    };
    std::vector<FixedJointRequest> requests;
    std::vector<Range> ranges;
    std::vector<uint64_t> jointIds;
    std::vector<uint32_t> rows;
    mutable std::shared_ptr<rhi::ComputeBuffer> requestBuffer;
    mutable std::shared_ptr<rhi::ComputeBuffer> outputBuffer;
    size_t readbackIndex = 0;
};

void InxPhyGpuSceneRuntime::AppendFixedJoints(FixedOutput &output, const InxPhyGpuBodyPoseRows &,
                                              std::vector<FixedJointRequest> requests)
{
    if (requests.empty())
        return;
    if (!m_fixedJointPlan || m_fixedJointPlan->requests != requests) {
        auto plan = std::make_shared<FixedJointPlan>();
        plan->requests = std::move(requests);
        plan->ranges.reserve(plan->requests.size());
        for (const auto &req : plan->requests) {
            if (req.worldId != m_layout->worlds.front().bodies.front().bodyId && m_layout->worlds.size() > 1) {
                // Multi-world joint batches use explicit PrepareJointMotion; sticky joints target single-world scripts.
            }
            const auto world = m_layout->WorldRow(req.worldId);
            if (world != 0)
                continue;
            const auto &joints = m_layout->worlds[world].joints;
            const auto first = plan->jointIds.size();
            for (const auto id : req.jointIds) {
                const auto found = joints.find(id);
                if (found != joints.end()) {
                    plan->jointIds.push_back(id);
                    plan->rows.push_back(found->second.row);
                }
            }
            if (plan->jointIds.size() > first)
                plan->ranges.push_back({world, first, plan->jointIds.size() - first});
        }
        m_fixedJointPlan = std::move(plan);
    }
    auto plan = std::const_pointer_cast<FixedJointPlan>(m_fixedJointPlan);
    if (plan->rows.empty())
        return;
    plan->readbackIndex = output.reads.size();
    const PhysicsGpuPoseSource worldZeroPose{m_step->BodyStates(), 0, m_bodyCount};
    m_step->AppendFixedJointMotion(worldZeroPose, plan->rows, plan->requestBuffer, plan->outputBuffer, output.uploads,
                                   output.dispatches, output.reads);
    output.joints = plan;
}

std::optional<InxPhyGpuHostBody> InxPhyGpuSceneRuntime::ReadHostBody(const InxPhyGpuFixedPublication &publication,
                                                                     uint32_t world, uint32_t engineBody) const
{
    if (publication.m_layout != m_layout || publication.hostBodies.empty())
        return std::nullopt;
    const auto &layout = m_layout->worlds.at(world);
    const auto row = layout.BodyRow(engineBody);
    if (!row)
        return std::nullopt;
    const auto &raw = publication.hostBodies.at(uint64_t{world} * m_bodyCount + *row);
    return DecodeHostBody(raw, engineBody, layout.bodies[*row].shapeRevision);
}

InxPhyGpuSceneBodyRead InxPhyGpuSceneRuntime::PrepareBodyRead(const InxPhyGpuFixedPublication &publication,
                                                              uint32_t world,
                                                              const std::vector<uint32_t> &engineBodies) const
{
    if (publication.m_layout != m_layout)
        throw std::invalid_argument("inxphygpu body read does not match its scene publication");
    auto source = publication.GatherMotion(world, engineBodies);
    constexpr auto fields = static_cast<PhysicsStateFields>(static_cast<uint32_t>(PhysicsStateFields::Position) |
                                                            static_cast<uint32_t>(PhysicsStateFields::Rotation) |
                                                            static_cast<uint32_t>(PhysicsStateFields::CenterOfMass) |
                                                            static_cast<uint32_t>(PhysicsStateFields::LinearVelocity) |
                                                            static_cast<uint32_t>(PhysicsStateFields::AngularVelocity));
    InxPhyGpuSceneBodyRead result;
    result.identity = publication.worlds[world].identity;
    auto host = m_host;
    result.m_motion = PhysicsGpuMotionRead::Prepare(host, source.poses, std::move(source.bodies), fields);
    result.packet = result.m_motion.packet;
    return result;
}

InxPhyGpuSceneShapeRead InxPhyGpuSceneRuntime::PrepareBodyShapes(const InxPhyGpuFixedPublication &publication,
                                                                 uint32_t world, uint32_t body, bool triggers) const
{
    if (publication.m_layout != m_layout)
        throw std::invalid_argument("inxphygpu shape read does not match its scene publication");
    const auto row = m_layout->worlds.at(world).BodyRow(body);
    if (!row)
        throw std::invalid_argument("inxphygpu shape read requires an accepted body in the selected world");
    InxPhyGpuSceneShapeRead result;
    result.identity = publication.worlds[world].identity;
    for (auto i = m_layout->surfaceOffsets[*row]; i < m_layout->surfaceOffsets[*row + 1]; ++i) {
        const auto &[first, last] = m_layout->colliderGeometry[i];
        for (uint32_t leaf = first; leaf < last; ++leaf)
            if (triggers || (m_layout->geometries[leaf].flags & 2u) == 0)
                result.m_leaves.push_back(leaf);
    }
    if (result.m_leaves.empty())
        return result;

    result.m_layout = m_layout;
    result.m_world = world;
    result.m_body = *row;
    auto source = publication.GatherMotion(world, {body});
    constexpr auto fields = static_cast<PhysicsStateFields>(static_cast<uint32_t>(PhysicsStateFields::Rotation) |
                                                            static_cast<uint32_t>(PhysicsStateFields::CenterOfMass) |
                                                            static_cast<uint32_t>(PhysicsStateFields::LinearVelocity) |
                                                            static_cast<uint32_t>(PhysicsStateFields::AngularVelocity));
    auto host = m_host;
    result.m_motion = PhysicsGpuMotionRead::Prepare(host, source.poses, std::move(source.bodies), fields);
    result.packet = result.m_motion.packet;
    return result;
}

PhysicsGpuJointMotionRead InxPhyGpuSceneRuntime::PrepareJointMotion(const InxPhyGpuFixedPublication &publication,
                                                                    uint32_t world,
                                                                    const std::vector<uint64_t> &jointIds,
                                                                    bool readback,
                                                                    std::optional<InxPhyGpuSceneJointKind> kind) const
{
    if (publication.m_layout != m_layout)
        throw std::invalid_argument("inxphygpu joint motion does not match its scene publication");
    const auto source = publication.PoseSource(world);
    const auto &joints = m_layout->worlds[world].joints;
    std::vector<uint32_t> rows;
    rows.reserve(jointIds.size());
    for (const auto id : jointIds) {
        const auto joint = joints.find(id);
        if (joint == joints.end() || (kind && joint->second.kind != *kind))
            throw std::invalid_argument("inxphygpu joint motion requires an accepted joint of the requested kind");
        rows.push_back(joint->second.row);
    }
    return m_step->PrepareJointMotion(source, rows, readback);
}

InxPhyGpuSceneRayBatch InxPhyGpuSceneRuntime::PrepareDeviceRaycast(const InxPhyGpuFixedPublication &publication,
                                                                   uint32_t world, const InxPhyGpuDeviceRays &rays,
                                                                   const PhysicsDeviceRayOutputs *outputs) const
{
    if (publication.m_layout != m_layout)
        throw std::invalid_argument("inxphygpu ray batch does not match its scene publication");
    InxPhyGpuSceneRayBatch result;
    const auto source = publication.PoseSource(world);
    result.identity = publication.worlds[world].identity;
    result.query = m_step->PreparePublishedRays(source, rays.count, false, {}, &rays, outputs);
    return result;
}

InxPhyGpuSceneRayBatch InxPhyGpuSceneRuntime::PrepareRaycast(const InxPhyGpuFixedPublication &publication,
                                                             uint32_t world, const std::vector<InxPhyGpuRay> &rays,
                                                             bool readback, const PhysicsDeviceRayOutputs *outputs,
                                                             uint32_t allHitCapacity) const
{
    if (publication.m_layout != m_layout || rays.size() > UINT32_MAX ||
        (allHitCapacity && (rays.size() != 1 || outputs)))
        throw std::invalid_argument("inxphygpu ray batch does not match its scene publication");
    const auto source = publication.PoseSource(world);
    InxPhyGpuSceneRayBatch result;
    result.identity = publication.worlds[world].identity;
    result.query = m_step->PreparePublishedRays(source, static_cast<uint32_t>(rays.size()), readback, {}, nullptr,
                                                outputs, allHitCapacity, &rays);
    if (readback) {
        result.m_layout = publication.m_layout;
        result.m_world = world;
        result.m_allHitCapacity = allHitCapacity;
        result.m_lines.reserve(rays.size());
        for (const auto &ray : rays)
            result.m_lines.push_back({{ray.originLimit[0], ray.originLimit[1], ray.originLimit[2]},
                                      {ray.direction[0], ray.direction[1], ray.direction[2]}});
    }
    return result;
}

InxPhyGpuSceneRayBatch InxPhyGpuSceneRuntime::PrepareColliderRaycast(const InxPhyGpuFixedPublication &publication,
                                                                     uint32_t world, uint32_t bodyId,
                                                                     uint64_t colliderId, uint64_t generation,
                                                                     InxPhyGpuRay ray) const
{
    const auto range = m_layout->ColliderRange(world, bodyId, colliderId, generation);
    if (!range)
        return {};
    ray.filter = {range->first, range->second, InxPhyGpuRayTargetGeometry, 0};
    return PrepareRaycast(publication, world, {ray}, true);
}

InxPhyGpuSceneBodyBoundsRead InxPhyGpuSceneRuntime::PrepareBodyBounds(const InxPhyGpuFixedPublication &publication,
                                                                      uint32_t world, const ModelVector &minimum,
                                                                      const ModelVector &maximum, uint32_t layers,
                                                                      bool triggers) const
{
    if (publication.m_layout != m_layout)
        throw std::invalid_argument("inxphygpu body bounds do not match the scene publication");
    InxPhyGpuSceneBodyBoundsRead result;
    result.identity = publication.worlds.at(world).identity;
    result.query =
        m_step->PreparePublishedBodyBounds(publication.PoseSource(world), minimum, maximum, layers, triggers);
    result.m_layout = m_layout;
    result.m_world = world;
    return result;
}

std::shared_ptr<rhi::PreparedComputeBatch>
InxPhyGpuSceneRuntime::PrepareClosestPoint(const InxPhyGpuFixedPublication &publication, uint32_t world,
                                           uint32_t bodyId, uint64_t colliderId, uint64_t generation,
                                           const ModelVector &point, bool closedMesh) const
{
    if (publication.m_layout != m_layout)
        throw std::invalid_argument("inxphygpu closest point does not match the scene publication");
    const auto range = m_layout->ColliderRange(world, bodyId, colliderId, generation);
    if (!range)
        return {};
    return m_step->PreparePublishedClosestPoint(publication.PoseSource(world), point, range->first, range->second,
                                                closedMesh);
}

InxPhyGpuSceneVolumeRead InxPhyGpuSceneRuntime::PrepareOverlap(const InxPhyGpuFixedPublication &publication,
                                                               uint32_t world, const InxPhyGpuQueryVolume &volume) const
{
    if (publication.m_layout != m_layout)
        throw std::invalid_argument("inxphygpu overlap does not match its scene publication");
    InxPhyGpuSceneVolumeRead result;
    result.packet = m_step->PreparePublishedOverlap(publication.PoseSource(world), volume);
    result.m_layout = m_layout;
    result.m_world = world;
    return result;
}

InxPhyGpuSceneVolumeRead InxPhyGpuSceneRuntime::PrepareShapeCast(const InxPhyGpuFixedPublication &publication,
                                                                 uint32_t world, const InxPhyGpuQueryVolume &volume,
                                                                 const ModelVector &motion, float maximum,
                                                                 const InxPhyGpuSceneSweepSource *swept,
                                                                 const PhysicsColliderPairs &ignored) const
{
    if (publication.m_layout != m_layout)
        throw std::invalid_argument("inxphygpu shape cast does not match its scene publication");
    const auto &selected = m_layout->worlds.at(world);
    const auto &geometries = m_layout->geometries;
    std::vector<ModelWords> exclusions;
    if (swept) {
        const auto self = std::pair{swept->colliderId, swept->generation};
        const auto ownsBody = m_layout->ColliderRange(world, swept->bodyId, self.first, self.second).has_value();
        exclusions.resize((geometries.size() + 127) / 128);
        for (uint32_t row = 0; row < geometries.size(); ++row) {
            const auto &leaf = geometries[row];
            const auto &body = selected.bodies[leaf.body];
            bool exclude = ownsBody && body.bodyId == swept->bodyId;
            if (!exclude && !body.surfaces.empty()) {
                const auto &surface = body.surfaces[leaf.surface];
                const auto other = std::pair{surface.colliderId, surface.generation};
                const auto [first, second] = std::minmax(self, other);
                const PhysicsColliderPair pair{first.first, first.second, second.first, second.second};
                exclude = swept->gameObjectId == surface.gameObjectId ||
                          std::binary_search(ignored.begin(), ignored.end(), pair);
            }
            if (exclude)
                exclusions[row / 128][(row / 32) % 4] |= uint32_t{1} << (row % 32);
        }
    }
    InxPhyGpuSceneVolumeRead result;
    result.packet =
        m_step->PreparePublishedShapeCast(m_target, publication.PoseSource(world), volume, motion, maximum, exclusions,
                                          [&](uint32_t row) { return selected.bodies[geometries[row].body].bodyId; });
    result.m_layout = m_layout;
    result.m_world = world;
    return result;
}

std::vector<uint32_t> InxPhyGpuSceneBodyBoundsRead::ReadHostBodyIds() const
{
    std::vector<uint32_t> ids;
    for (const auto row : query.ReadMatchingRows())
        ids.push_back(m_layout->worlds[m_world].bodies[row].bodyId);
    return ids;
}

struct InxPhyGpuSceneRuntime::FixedParticlePlan
{
    uint32_t worldRow = 0;
    const Scene *scene = nullptr;
    const InxPhyGpuFixedPublication *priorPublication = nullptr;
    const particle::GpuParticleCollisionDevicePayload *stickyBase = nullptr;
    const particle::GpuParticleCollisionDevicePayload *stickyBaseAlt = nullptr;
    bool hasPriorMoving = false;
    bool hasStickyMoving = false;
    bool hasStickyMovingAlt = false;
    InxPhyGpuParticleExport::Work priorMovingWork;
    InxPhyGpuParticleExport::Work stickyMovingWork;
    InxPhyGpuParticleExport::Work stickyMovingAltWork;
    InxPhyGpuParticleExport::Work stationaryWork;
    uint64_t inlineTransferBytes = 0;
};

void InxPhyGpuSceneRuntime::AppendFixedParticles(FixedOutput &output, const FixedParticleRequest &request)
{
    if (!request.scene || request.worldRow >= m_layout->worlds.size())
        return;
    if (m_particleSurfaces.size() < m_layout->worlds.size())
        m_particleSurfaces.resize(m_layout->worlds.size());
    if (!m_particleSurfaces[request.worldRow]) {
        const auto &bodies = m_layout->worlds.at(request.worldRow).bodies;
        std::vector<InxPhyGpuParticleSurface> built;
        built.reserve(m_layout->geometries.size());
        for (uint32_t row = 0; row < m_layout->geometries.size(); ++row) {
            const auto &geometry = m_layout->geometries[row];
            const auto &body = bodies[geometry.body];
            if (geometry.surface >= body.surfaces.size())
                continue;
            const auto &surface = body.surfaces[geometry.surface];
            built.push_back(
                {{surface.colliderId, surface.generation, geometry.subshape, 0,
                  static_cast<uintptr_t>(body.shapeRevision + 1)},
                 {{row, NoModelIndex, static_cast<uint32_t>(surface.generation),
                   static_cast<uint32_t>(surface.generation >> 32u)},
                  {static_cast<uint32_t>(surface.colliderId), static_cast<uint32_t>(surface.colliderId >> 32u),
                   static_cast<uint32_t>(surface.gameObjectId), static_cast<uint32_t>(surface.gameObjectId >> 32u)},
                  {geometry.layers, (geometry.flags >> 1u) & 1u, 0u, 0u},
                  geometry.halfBounds,
                  geometry.boundsCenter,
                  m_layout->Material(request.worldRow, row)},
                 surface.target,
                 (geometry.flags & 1u) != 0u});
        }
        m_particleSurfaces[request.worldRow].emplace(std::move(built));
    }
    if (!m_particles)
        m_particles = std::make_unique<InxPhyGpuParticleExport>(m_host, m_target);
    const PhysicsGpuPoseSource poseSource{m_step->BodyStates(), request.worldRow * m_bodyCount, m_bodyCount};
    const InxPhyGpuParticleExport::Source source{m_step->PublishedParticleGeometry(), poseSource,
                                                 *m_particleSurfaces[request.worldRow], request.identity, m_layout};
    auto plan = std::make_shared<FixedParticlePlan>();
    plan->worldRow = request.worldRow;
    plan->scene = request.scene;
    const uint32_t estRefs = request.priorPubPayload     ? request.priorPubPayload->gridRefCount
                             : request.stickyPrevious    ? request.stickyPrevious->gridRefCount
                             : request.stickyPreviousAlt ? request.stickyPreviousAlt->gridRefCount
                                                         : 0u;
    const size_t particleReadsStart = output.reads.size();
    uint64_t nextRev = request.revision;
    if (request.priorPubPayload) {
        plan->hasPriorMoving = true;
        plan->priorPublication = request.priorPublication;
        plan->priorMovingWork =
            m_particles->PrepareInline(m_host, source, request.scene, request.priorPubPayload, nextRev++, estRefs,
                                       output.uploads, output.dispatches, output.reads, 192u, 24u);
    }
    if (request.stickyPrevious &&
        (!request.priorPublication || request.stickyPrevious->sourcePublication.get() != request.priorPublication)) {
        plan->hasStickyMoving = true;
        plan->stickyBase = request.stickyPrevious.get();
        plan->stickyMovingWork =
            m_particles->PrepareInline(m_host, source, request.scene, request.stickyPrevious, nextRev++, estRefs,
                                       output.uploads, output.dispatches, output.reads, 192u, 24u);
    }
    if (request.stickyPreviousAlt && request.stickyPreviousAlt != request.stickyPrevious &&
        (!request.priorPublication || request.stickyPreviousAlt->sourcePublication.get() != request.priorPublication)) {
        plan->hasStickyMovingAlt = true;
        plan->stickyBaseAlt = request.stickyPreviousAlt.get();
        plan->stickyMovingAltWork =
            m_particles->PrepareInline(m_host, source, request.scene, request.stickyPreviousAlt, nextRev++, estRefs,
                                       output.uploads, output.dispatches, output.reads, 192u, 24u);
    }
    const std::shared_ptr<const particle::GpuParticleCollisionDevicePayload> stationaryBase =
        plan->hasPriorMoving    ? plan->priorMovingWork.Payload()
        : plan->hasStickyMoving ? plan->stickyMovingWork.Payload()
                                : nullptr;
    plan->stationaryWork = m_particles->PrepareInline(m_host, source, request.scene, stationaryBase, nextRev++, estRefs,
                                                      output.uploads, output.dispatches, output.reads, 192u, 24u);
    for (size_t i = particleReadsStart; i < output.reads.size(); ++i)
        plan->inlineTransferBytes += output.reads[i].byteSize;
    output.particles = std::move(plan);
}

InxPhyGpuSceneRuntime::PublicationWork InxPhyGpuSceneRuntime::PrepareParticleCollision(
    const InxPhyGpuFixedPublication &publication, uint32_t world, const Scene *scene,
    const std::shared_ptr<const particle::GpuParticleCollisionDevicePayload> &previous, uint64_t revision,
    ParticleConsumer publish)
{
    if (publication.m_layout != m_layout)
        throw std::invalid_argument("inxphygpu particle source does not match the scene publication");
    if (m_particleSurfaces.size() < m_layout->worlds.size())
        m_particleSurfaces.resize(m_layout->worlds.size());
    if (!m_particleSurfaces[world]) {
        const auto &bodies = m_layout->worlds.at(world).bodies;
        std::vector<InxPhyGpuParticleSurface> built;
        built.reserve(m_layout->geometries.size());
        for (uint32_t row = 0; row < m_layout->geometries.size(); ++row) {
            const auto &geometry = m_layout->geometries[row];
            const auto &body = bodies[geometry.body];
            if (geometry.surface >= body.surfaces.size())
                continue;
            const auto &surface = body.surfaces[geometry.surface];
            built.push_back(
                {{surface.colliderId, surface.generation, geometry.subshape, 0,
                  static_cast<uintptr_t>(body.shapeRevision + 1)},
                 {{row, NoModelIndex, static_cast<uint32_t>(surface.generation),
                   static_cast<uint32_t>(surface.generation >> 32u)},
                  {static_cast<uint32_t>(surface.colliderId), static_cast<uint32_t>(surface.colliderId >> 32u),
                   static_cast<uint32_t>(surface.gameObjectId), static_cast<uint32_t>(surface.gameObjectId >> 32u)},
                  {geometry.layers, (geometry.flags >> 1u) & 1u, 0u, 0u},
                  geometry.halfBounds,
                  geometry.boundsCenter,
                  m_layout->Material(world, row)},
                 surface.target,
                 (geometry.flags & 1u) != 0u});
        }
        m_particleSurfaces[world].emplace(std::move(built));
    }
    const auto &surfaces = *m_particleSurfaces[world];
    if (!m_particles)
        m_particles = std::make_unique<InxPhyGpuParticleExport>(m_host, m_target);
    const InxPhyGpuParticleExport::Source source{m_step->PublishedParticleGeometry(), publication.PoseSource(world),
                                                 surfaces, publication.worlds.at(world).identity, m_layout};
    auto work = std::make_shared<InxPhyGpuParticleExport::Work>(
        m_particles->Prepare(m_host, source, scene, previous, revision));
    return {work->packet, {}, [this, work, publish = std::move(publish)](const auto &) mutable -> PublicationWork {
                auto packet = work->PrepareGrid(m_host);
                if (!packet) {
                    publish(work->Finish());
                    return {};
                }
                return {std::move(packet), [work, publish = std::move(publish)] { publish(work->Finish()); }};
            }};
}

FrameWorkFacts InxPhyGpuSceneRuntime::Describe() const
{
    FrameWorkFacts facts;
    facts.pending = m_operation || m_packet || m_receipt;
    facts.observe = m_receipt.has_value() || m_initializing.has_value();
    if (m_receipt) {
        facts.gpuBusy = !m_receipt->ready;
        facts.host = {m_generation, 0, m_receipt->ready, false};
    } else if (m_packet && (m_preservation || !(m_packet->RequiresPreparation() || m_packet->HasPreservationWork()))) {
        facts.gpu = {m_generation, 0, true, static_cast<bool>(m_operation)};
    } else if (m_packet && m_packet->IsPipelinePreparationBlocked()) {
        facts.workerBusy = true;
        facts.observe = true;
    } else if (facts.pending) {
        facts.host = {m_generation, 0, true, false};
    }
    return facts;
}

bool InxPhyGpuSceneRuntime::Advance(bool gpu, uint64_t token)
{
    if (token != m_generation)
        return false;
    if (gpu)
        return Submit();
    if (m_receipt) {
        if (!m_receipt->ready)
            return false;
        Finish();
    } else if (m_packet) {
        const bool urgent = m_packetKind == Packet::Fixed || m_work.IsRequiredService();
        const auto bytes =
            urgent ? UINT64_MAX : std::max(uint64_t{4}, m_work.ResourceRemaining(FrameWorkResource::Transfer));
        auto prepared = m_packet->PreparePreservation(bytes, true, true);
#if defined(__ANDROID__)
        if (!prepared.ready) {
            static unsigned waits = 0;
            ++waits;
            if ((waits & (waits - 1)) == 0)
                INX_CCD_DIAG("preservation_wait kind=%u count=%u", unsigned(m_packetKind), waits);
        }
#endif
        if (!prepared.ready)
            return false;
        m_preservation = std::move(prepared.copy);
    } else if (m_operation->integrate) {
        const auto &enabled = FixedEnabledWorlds();
        bool needsWorldClock = false;
        for (size_t world = 0; world < enabled.size() && !needsWorldClock; ++world)
            needsWorldClock = enabled[world] && m_acceptedWorlds[world].clockOnDevice;
        if (m_quiescentStreak >= 2 && !needsWorldClock && m_step->SupportsQuiescentFixedSkip() && !m_poseTargets &&
            !m_kinematicTargets && m_pendingWrenchRows.empty() && !m_operation->host &&
            !m_operation->requiresContactStep && m_operation->reportFilterUpdates.empty() &&
            m_operation->commands.empty() && m_operation->jointUpdates.empty() && m_operation->fixedInputs.empty() &&
            m_operation->projectStages.empty() && m_operation->enabledWorldUpdate.empty() &&
            !m_operation->prepareFixedOutput && !m_operation->recordConstraints) {
            const auto nowNs = static_cast<uint64_t>(std::chrono::duration_cast<std::chrono::nanoseconds>(
                                                         std::chrono::steady_clock::now().time_since_epoch())
                                                         .count());
            m_lastFixedSubmitNs = m_lastFixedCompleteNs = nowNs;
            m_submissionTiming = {};
            m_lastFixedDeviceNs = 0;
            m_quiescentClockCatchup = true;
            auto result = CapturePublication(m_step->BodyStates()->GetLastWriteSubmission());
            result.m_integrated = true;
            FinishAcceptedFixed(std::move(result), nullptr, nullptr, true);
            ++m_generation;
            return true;
        }
        const auto output = m_operation->host ? InxPhyGpuBodyPublication::Cpu : InxPhyGpuBodyPublication::Status;
        INX_CCD_DIAG("fixed_prepare_begin ticks=%u reports=%d", unsigned(m_operation->fixedTicks),
                     int(m_operation->captureContacts));
        FixedOutput outputWork;
        if (auto prepare = std::exchange(m_operation->prepareFixedOutput, {}))
            outputWork = prepare(MakeRenderPoseRows(m_step->BodyStates(), m_layout, m_bodyCount));
        if (m_quiescentClockCatchup) {
            AppendQuiescentClockSync(outputWork.uploads);
            m_quiescentStreak = 0;
        }
        for (const auto &[worldRow, filterWords] : m_operation->reportFilterUpdates)
            m_step->AppendContactReportFilter(outputWork.uploads, worldRow, filterWords);
        if (!m_operation->commands.empty() || !m_operation->jointUpdates.empty() || !m_operation->projectStages.empty())
            m_quiescentStreak = 0;
        if (m_step->JointState()) {
            m_operation->jointReactionReadIndex = outputWork.reads.size();
            outputWork.reads.push_back({m_step->JointState(), 0, m_step->JointState()->GetByteSize()});
            outputWork.reads.push_back({m_step->JointReactions(), 0, m_step->JointReactions()->GetByteSize()});
        }
        m_operation->fixedOutputReadCount = outputWork.reads.size();
        m_operation->fixedMotion = std::move(outputWork.motion);
        m_operation->fixedMotionTransferBytes = 0;
        if (m_operation->fixedMotion) {
            for (const auto &r : m_operation->fixedMotion->reads)
                m_operation->fixedMotionTransferBytes += r.byteSize;
        }
        m_operation->fixedJoints = std::move(outputWork.joints);
        m_operation->fixedParticles = std::move(outputWork.particles);
        const bool packedStatus = m_operation->fixedMotion && m_operation->fixedMotion->motion.PacksFixedStatus();
        INX_CCD_DIAG("controlled_prepare_begin reads=%zu", outputWork.reads.size());
        m_packet = m_step->PrepareControlled(
            std::move(m_operation->commands), output, std::move(outputWork.uploads), m_operation->captureContacts,
            std::move(m_operation->jointUpdates), m_operation->fixedInputs, std::move(m_operation->projectStages),
            std::move(outputWork.dispatches), m_operation->fixedTicks, std::move(outputWork.reads),
            m_operation->enabledWorldUpdate, m_operation->activeWorlds, packedStatus,
            m_operation->recordConstraints ? &m_operation->constraintTape : nullptr);
        INX_CCD_DIAG("controlled_prepare_end dispatches=%llu", (unsigned long long)m_packet->GetDispatchCount());
        if (m_quiescentClockCatchup)
            AcceptQuiescentClockSync();
        m_operation->sealFixedOutput = std::move(outputWork.seal);
        m_packetKind = Packet::Fixed;
    } else if (m_operation->commands.empty() && m_operation->jointUpdates.empty() &&
               m_operation->projectStages.empty()) {
        auto result = CapturePublication(m_step->BodyStates()->GetLastWriteSubmission());
        result.worlds = m_acceptedWorlds;
        PrepareConsumer(std::move(result));
    } else {
        std::vector<rhi::ComputeBufferUpdate> clockUpdates;
        if (m_quiescentClockCatchup)
            AppendQuiescentClockSync(clockUpdates);
        m_quiescentStreak = 0;
        m_packet = m_step->PrepareEdits(std::move(m_operation->commands), std::move(m_operation->jointUpdates),
                                        std::move(clockUpdates), std::move(m_operation->projectStages));
        if (m_quiescentClockCatchup)
            AcceptQuiescentClockSync();
        m_packetKind = Packet::Edit;
    }
    ++m_generation;
    return true;
}

void InxPhyGpuSceneRuntime::AppendQuiescentClockSync(std::vector<rhi::ComputeBufferUpdate> &updates) const
{
    std::vector<InxPhyGpuStateHandoff::WorldClockSeed> seeds;
    seeds.reserve(m_acceptedWorlds.size());
    for (uint32_t world = 0; world < m_acceptedWorlds.size(); ++world) {
        const auto &accepted = m_acceptedWorlds[world];
        if (accepted.quiescentHeader)
            seeds.push_back({world, accepted.clockSeconds, accepted.solverStep});
    }
    m_step->AppendWorldClockSync(updates, seeds);
}

void InxPhyGpuSceneRuntime::AcceptQuiescentClockSync() noexcept
{
    m_quiescentClockCatchup = false;
    for (auto &accepted : m_acceptedWorlds)
        accepted.quiescentHeader = false;
}

bool InxPhyGpuSceneRuntime::Submit()
{
    const auto &packet = m_preservation ? m_preservation : m_packet;
    const auto kind = m_preservation ? Packet::Preserve : m_packetKind;
    const auto bytes = packet->GetTransferBytes();
    const auto fixedTicks = kind == Packet::Fixed ? m_operation->fixedTicks : 0;
    const auto prediction = fixedTicks && m_fixedGpuNanoseconds != 0
                                ? m_fixedGpuNanoseconds * fixedTicks
                                : 4'000 * std::max(uint64_t{1}, packet->GetDispatchCount());
    if (!m_work.CanAdmitResource(FrameWorkResource::Gpu, prediction, true) ||
        (bytes != 0 && !m_work.CanAdmitResource(FrameWorkResource::Transfer, bytes, true))) {
#if defined(__ANDROID__)
        static unsigned waits = 0;
        ++waits;
        if ((waits & (waits - 1)) == 0)
            INX_CCD_DIAG("packet_budget_wait kind=%u count=%u", unsigned(kind), waits);
#endif
        return false;
    }
    const uint64_t submitNs = SteadyClockNs();
    const auto makeReceipt = [&] {
        return Receipt{packet->GetCompletion(),
                       kind,
                       m_work.Opportunity(),
                       m_work.RecordAcceptedResource(FrameWorkResource::Gpu, prediction),
                       bytes == 0 ? 0 : m_work.RecordAcceptedResource(FrameWorkResource::Transfer, bytes),
                       bytes,
                       fixedTicks,
                       submitNs};
    };
    try {
        if (fixedTicks) {
            m_lastFixedSubmitNs = submitNs;
        }
        if (!packet->TrySubmit()) {
#if defined(__ANDROID__)
            static unsigned refusals = 0;
            ++refusals;
            if ((refusals & (refusals - 1)) == 0)
                INX_CCD_DIAG("packet_submit_wait kind=%u count=%u", unsigned(kind), refusals);
#endif
            return false;
        }
    } catch (...) {
        // RHI acceptance precedes host bookkeeping. Retire an accepted packet through its receipt.
        if (packet->GetSubmission().IsValid())
            m_receipt.emplace(makeReceipt());
        throw;
    }
    if (fixedTicks)
        m_submissionTiming = {SteadyClockNs()};
    auto receipt = makeReceipt();
    INX_CCD_DIAG("packet_accepted kind=%u serial=%llu", unsigned(kind),
                 (unsigned long long)packet->GetSubmission().serial);
    if (fixedTicks) {
        if (m_fixedGpuNanoseconds == 0)
            m_fixedGpuNanoseconds = prediction / fixedTicks;
        for (const auto &accept : m_operation->acceptProjectStages)
            accept();
        m_operation->acceptProjectStages.clear();
        for (auto &[worldRow, filterWords] : m_operation->reportFilterUpdates)
            m_activeReportFilters[worldRow] = std::move(filterWords);
        m_operation->reportFilterUpdates.clear();
    }
    if (kind == Packet::Initialize && m_operation && m_operation->integrate) {
        // Acceptance published the buffer write tickets. Fixed records its reads
        // against those tickets, so the CPU can prepare and enqueue it now. The
        // queue owns the submitted storage; retain the receipt until observed.
        m_initializing.emplace(std::move(receipt));
        m_packet.reset();
    } else {
        m_receipt.emplace(std::move(receipt));
    }
    ++m_generation;
    return true;
}

void InxPhyGpuSceneRuntime::Observe()
{
    if (m_initializing) {
        if (!m_initializing->completion.IsComplete())
            return;
        AccountReceipt(*m_initializing, SteadyClockNs());
        m_initializing.reset();
    }
    if (m_receipt && !m_receipt->ready && m_receipt->completion.IsComplete()) {
        INX_CCD_DIAG("packet_complete kind=%u serial=%llu", unsigned(m_receipt->kind),
                     (unsigned long long)m_receipt->completion.GetSubmission().serial);
        if (m_receipt->fixedTicks && !m_submissionTiming.observedNs)
            m_submissionTiming.observedNs = SteadyClockNs();
        m_receipt->ready = true;
        ++m_generation;
        m_work.ReportProgress();
    }
}

void InxPhyGpuSceneRuntime::AccountReceipt(const Receipt &receipt, uint64_t finishWallNs)
{
    if (receipt.fixedTicks) {
        m_lastFixedCompleteNs = finishWallNs;
        m_fixedWallNanoseconds =
            (std::max)(uint64_t{1}, (m_lastFixedCompleteNs - m_lastFixedSubmitNs) / receipt.fixedTicks);
        m_lastFixedDeviceNs = 0;
    }
    const auto measured = receipt.completion.GetDeviceElapsedNanoseconds();
    if (receipt.kind == Packet::Initialize)
        m_initializationTiming = {receipt.submitWallNs, finishWallNs, static_cast<uint64_t>(measured.value_or(0)), 1,
                                  measured.has_value()};
    if (measured) {
        const auto nanos = static_cast<uint64_t>(*measured);
        m_work.ObserveResource(FrameWorkResource::Gpu, nanos, receipt.opportunity, receipt.gpuGrant);
        if (receipt.fixedTicks) {
            m_fixedGpuNanoseconds = std::max(uint64_t{1}, nanos / receipt.fixedTicks);
            m_lastFixedDeviceNs = nanos;
        }
    }
    if (receipt.transferBytes != 0)
        m_work.ObserveResource(FrameWorkResource::Transfer, receipt.transferBytes, receipt.opportunity,
                               receipt.transferGrant);
}

void InxPhyGpuSceneRuntime::Finish()
{
    const auto kind = m_receipt->kind;
    const uint64_t finishWallNs = SteadyClockNs();
    const uint64_t packetWallNs =
        finishWallNs >= m_receipt->submitWallNs ? (finishWallNs - m_receipt->submitWallNs) : 0;
    const uint64_t receiptTransferBytes = m_receipt->transferBytes;
    AccountReceipt(*m_receipt, finishWallNs);
    m_receipt.reset();
    if (kind == Packet::Preserve) {
        RecordReadbackStats(InxPhyGpuReadbackPurpose::StagingPreserve, 1, 1, receiptTransferBytes, receiptTransferBytes,
                            0, packetWallNs, 0);
        m_preservation.reset();
        return;
    }
    const auto packet = std::exchange(m_packet, {});
    if (m_retiring)
        return;
    if (kind == Packet::Initialize && !m_capacityHandoffCopies.empty()) {
        // Initialization reconstructs capacity-dependent scratch and derived
        // tables. Restore accepted persistent values afterwards, before exposing
        // an initial publication or accepting the retry's remaining ticks.
        m_packet = rhi::PrepareComputeBatch(m_host, {}, {}, {}, std::move(m_capacityHandoffCopies));
        m_capacityHandoffCopies.clear();
        m_packetKind = Packet::CapacityHandoff;
        return;
    }
    if (kind == Packet::Initialize || kind == Packet::CapacityHandoff) {
        if (!m_operation) {
            auto result = CapturePublication(packet->GetSubmission());
            result.worlds = m_acceptedWorlds;
            result.m_kinematicTargets = m_kinematicTargets;
            RetainWrenches(result, m_pendingWrenchRows);
            m_initialPublication.emplace(std::move(result));
        }
    } else if (kind == Packet::Fixed) {
        RecordReadbackStats(InxPhyGpuReadbackPurpose::FixedSummary, 0, 0, 0, 0, 0, packetWallNs, 0);
        FinishFixed(packet);
    } else if (kind == Packet::FixedStatusDetails) {
        RecordReadbackStats(InxPhyGpuReadbackPurpose::FixedStatusDetails, 0, 0, 0, 0, 0, packetWallNs, 0);
        FinishFixedStatusDetails(*packet);
    } else if (kind == Packet::Edit) {
        auto result = CapturePublication(packet->GetSubmission());
        result.worlds = m_acceptedWorlds;
        PrepareConsumer(std::move(result));
    } else if (kind == Packet::Reports) {
        RecordReadbackStats(InxPhyGpuReadbackPurpose::ContactReportsOverflow, 0, 0, 0, 0, 0, packetWallNs, 0);
        FinishReports(*packet);
    } else {
        const uint64_t sealStartNs = SteadyClockNs();
        if (auto seal = std::exchange(m_sealConsumer, {}))
            seal();
        auto next = std::exchange(m_continueConsumer, {});
        const uint64_t sealEndNs = SteadyClockNs();
        RecordReadbackStats(InxPhyGpuReadbackPurpose::ConsumerContinuation, 1, 1, receiptTransferBytes,
                            receiptTransferBytes, 0, packetWallNs,
                            sealEndNs >= sealStartNs ? sealEndNs - sealStartNs : 0);
        ContinueConsumer(next ? next(*m_pendingPublication) : PublicationWork{});
    }
}

InxPhyGpuFixedPublication InxPhyGpuSceneRuntime::CapturePublication(rhi::SubmissionTicket submission) const
{
    InxPhyGpuFixedPublication result;
    result.m_layout = m_layout;
    result.m_poseTargets = m_operation && m_operation->poseTargets ? m_operation->poseTargets : m_poseTargets;
    result.submission = submission;
    result.bodyStates = m_step->BodyStates()->Freeze();
    // Anchor rows are assigned once at initialization. Drive updates touch other rows.
    result.m_jointParameters = m_step->SceneJointParameters();
    result.m_jointState = m_step->JointState();
    result.m_jointReaction = m_step->JointReactions();
    result.m_sharedConvexSource = m_step->SharedConvexSource();
    result.m_convexModelBuffer = m_step->FrozenConvexModelBuffer();
    result.m_reactionJointCount = m_step->ReactionJointCount();
    result.m_jointStates = m_latestJointStates;
    result.m_jointValues = m_latestJointValues;
    result.m_jointReactions = m_latestJointReactions;
    result.bodiesPerWorld = m_bodyCount;
    result.substeps = m_step->Substeps();
    result.worlds.reserve(m_layout->worlds.size());
    return result;
}

void InxPhyGpuSceneRuntime::RetainWrenches(InxPhyGpuFixedPublication &publication,
                                           std::vector<std::pair<uint32_t, uint32_t>> rows) const
{
    if (rows.empty())
        return;
    publication.m_pendingWrenchRows = std::move(rows);
    publication.m_pendingWrenches = m_step->PendingWrenches()->Freeze();
}

void InxPhyGpuSceneRuntime::FinishFixed(const std::shared_ptr<rhi::PreparedComputeBatch> &packet)
{
    auto result = CapturePublication(packet->GetSubmission());
    result.m_integrated = true;
    if (!m_operation->host && !m_step->FixedStatus()) {
        m_quiescentStreak = 0;
        FinishAcceptedFixed(std::move(result), nullptr, packet.get());
        return;
    }
    if (m_operation->host) {
        m_quiescentStreak = 0;
        const uint64_t readStartNs = SteadyClockNs();
        const auto readback = packet->Readback(m_operation->fixedOutputReadCount);
        const auto data = readback->GetData();
        result.hostBodies.resize(uint64_t{m_bodyCount} * m_layout->worlds.size());
        const auto bytes = result.hostBodies.size() * sizeof(InxPhyGpuBodyState);
        std::memcpy(result.hostBodies.data(), data.data(), bytes);
        const uint64_t readEndNs = SteadyClockNs();
        RecordReadbackStats(InxPhyGpuReadbackPurpose::HostBodiesInline, 1, 0, readback->GetByteSize(), data.size(), 0,
                            0, readEndNs >= readStartNs ? readEndNs - readStartNs : 0);
        FinishAcceptedFixed(std::move(result), data.data() + bytes, packet.get());
        return;
    }
    std::array<uint32_t, 3> summary{};
    const auto &motion = m_operation->fixedMotion;
    if (motion && motion->motion.PacksFixedStatus()) {
        const uint64_t readStartNs = SteadyClockNs();
        auto &words = m_operation->fixedMotionWords;
        words.swap(motion->readbackScratch);
        motion->motion.ReadWords(packet.get(), words);
        const uint64_t readEndNs = SteadyClockNs();
        m_operation->fixedMotionReadNs = readEndNs >= readStartNs ? readEndNs - readStartNs : 0;
        std::memcpy(summary.data(), words.back().data(), sizeof(summary));
        RecordReadbackStats(InxPhyGpuReadbackPurpose::FixedSummary, 1, 0, sizeof(summary), sizeof(summary), 0, 0, 0);
    } else {
        const uint64_t readStartNs = SteadyClockNs();
        const auto readback = packet->Readback(m_operation->fixedOutputReadCount);
        readback->ReadInto(summary.data(), sizeof(summary));
        const uint64_t readEndNs = SteadyClockNs();
        RecordReadbackStats(InxPhyGpuReadbackPurpose::FixedSummary, 1, 0, readback->GetByteSize(), sizeof(summary), 0,
                            0, readEndNs >= readStartNs ? readEndNs - readStartNs : 0);
    }
    INX_CCD_DIAG("fixed_summary status=%u awake=%u", summary[0], summary[1]);
    if (summary[0] == 0) {
        if (summary[1] == 0u && m_step->SupportsQuiescentFixedSkip() && !m_poseTargets && !m_kinematicTargets &&
            m_pendingWrenchRows.empty() && m_operation->projectStages.empty())
            m_quiescentStreak = std::min(2u, m_quiescentStreak + 1u);
        else
            m_quiescentStreak = 0;
        FinishAcceptedFixed(std::move(result), nullptr, packet.get());
        return;
    }
    m_quiescentStreak = 0;
    if (m_acceptedWorlds.size() == 1 && !m_acceptedWorlds.front().clockOnDevice) {
        FinishAcceptedFixed(std::move(result), nullptr, packet.get(), false, FixedRejection{summary[0], summary[2]});
        return;
    }
    m_failedFixedPacket = packet;
    m_pendingPublication.emplace(std::move(result));
    m_packet = m_step->PrepareFixedStatusDetails();
    m_packetKind = Packet::FixedStatusDetails;
}

void InxPhyGpuSceneRuntime::FinishFixedStatusDetails(const rhi::PreparedComputeBatch &packet)
{
    const uint64_t readStartNs = SteadyClockNs();
    auto readback = packet.Readback(0);
    const auto details = readback->GetData();
    const uint64_t readEndNs = SteadyClockNs();
    RecordReadbackStats(InxPhyGpuReadbackPurpose::FixedStatusDetails, 1, 1, readback->GetByteSize(), details.size(), 0,
                        0, readEndNs >= readStartNs ? readEndNs - readStartNs : 0);
    auto result = std::exchange(m_pendingPublication, std::nullopt);
    const auto fixed = std::exchange(m_failedFixedPacket, {});
    FinishAcceptedFixed(std::move(*result), details.data(), fixed.get());
}

void InxPhyGpuFixedPublication::DecodeJointReactions(std::vector<ModelWords> states,
                                                     const std::vector<ModelVector> &values,
                                                     const std::vector<uint32_t> *enabled) const
{
    m_jointStates = std::move(states);
    m_jointValues = values;
    m_jointReactions.clear();
    m_jointReactions.resize(worlds.size());
    if (!m_reactionJointCount)
        return;
    const auto bits = [](float value) {
        uint32_t out;
        std::memcpy(&out, &value, sizeof(out));
        return out;
    };
    for (uint32_t world = 0; world < worlds.size(); ++world) {
        if (!worlds[world].HasAcceptedOutput() || (enabled && !(*enabled)[world]))
            continue;
        auto &out = m_jointReactions[world];
        for (const auto &[id, binding] : m_layout->worlds[world].joints) {
            const auto row = uint64_t{world} * m_reactionJointCount + binding.row;
            if (row >= m_jointStates.size() || 2 * row + 1 >= values.size())
                continue;
            const auto &state = m_jointStates[row];
            if (!state[0] && !state[3])
                continue;
            const auto &force = values[2 * row];
            const auto &torque = values[2 * row + 1];
            PhysicsJointReaction reaction{id,
                                          {force[0], force[1], force[2]},
                                          {torque[0], torque[1], torque[2]},
                                          bits(force[3]),
                                          bits(torque[3]),
                                          UINT32_MAX};
            // Device Fixed ordinals rewind with snapshots, while the host's
            // publication identity remains monotonic. The Joint mirror owns
            // once-only delivery and is restored with the episode snapshot.
            if (state[0])
                reaction.breakSubstep = state[2];
            out.push_back(reaction);
        }
        std::sort(out.begin(), out.end(), [](const auto &a, const auto &b) { return a.jointId < b.jointId; });
    }
}

void InxPhyGpuFixedPublication::ResolveRestoredJointState() const
{
    if (!m_hasUnreadRestoredJoints)
        return;
    const auto values =
        rhi::CaptureComputeRanges(m_jointState->GetHost(), {{m_jointState, 0, m_jointState->GetByteSize()},
                                                            {m_jointReaction, 0, m_jointReaction->GetByteSize()}});
    const auto rows = uint64_t{m_reactionJointCount} * worlds.size();
    std::vector<ModelWords> states(rows);
    std::vector<ModelVector> reactions(2 * rows);
    std::memcpy(states.data(), values[0].data(), rows * sizeof(ModelWords));
    std::memcpy(reactions.data(), values[1].data(), 2 * rows * sizeof(ModelVector));
    DecodeJointReactions(std::move(states), reactions);
    m_hasUnreadRestoredJoints = false;
}

void InxPhyGpuSceneRuntime::RememberRestoredJointState(const InxPhyGpuFixedPublication &publication)
{
    publication.ResolveRestoredJointState();
    m_latestJointStates = publication.m_jointStates;
    m_latestJointValues = publication.m_jointValues;
    m_latestJointReactions = publication.m_jointReactions;
}

void InxPhyGpuSceneRuntime::FinishAcceptedFixed(InxPhyGpuFixedPublication result, const uint8_t *headers,
                                                const rhi::PreparedComputeBatch *packet, bool quiescentHeader,
                                                std::optional<FixedRejection> singleWorldRejection)
{
    result.m_quiescentSkipped = quiescentHeader;
    const auto worldCount = m_layout->worlds.size();
    const auto &enabled = FixedEnabledWorlds();
    for (size_t world = 0; world < worldCount; ++world) {
        auto row = m_acceptedWorlds[world];
        if (!enabled[world]) {
            result.m_unadvancedWorlds = true;
            row.status = 0;
            row.attemptedFixedStepIndex = row.identity.fixedStepIndex;
            row.completedTicks = 0;
            result.worlds.push_back(row);
            continue;
        }
        const auto &identity = m_operation->identities[world];
        uint32_t status = 0;
        uint32_t ticks = m_operation->fixedTicks;
        ModelWords header{};
        if (headers) {
            header = ReadWorldHeader(headers + world * sizeof(header));
            status = header[1];
            if (status != 0)
                ticks = header[3];
            INX_CCD_DIAG("fixed_detail world=%zu header=%u,%u,%u,%u requested=%u", world, header[0], header[1],
                         header[2], header[3], unsigned(m_operation->fixedTicks));
        } else if (singleWorldRejection) {
            status = singleWorldRejection->status;
            ticks = singleWorldRejection->completedTicks;
        }
        // On rejection the device carries the state and ordinal of the last accepted tick.
        if (ticks != 0) {
            row.identity = identity;
            row.identity.fixedStepIndex -= m_operation->fixedTicks - ticks;
        }
        float stepDuration = m_activeFixedInputs[world].duration;
        for (const auto &input : m_operation->fixedInputs) {
            if (input.world == world && input.durationChanged) {
                stepDuration = input.value.duration;
                break;
            }
        }
        if (!row.clockOnDevice) {
            row.clockSeconds += stepDuration * static_cast<float>(ticks);
            row.solverStep += ticks;
        } else if (headers) {
            row.clockSeconds = WorldHeaderTime(header);
            row.solverStep = header[2];
            row.clockOnDevice = false;
        }
        row.status = status;
        row.attemptedFixedStepIndex = identity.fixedStepIndex;
        row.completedTicks = ticks;
        row.quiescentHeader = quiescentHeader || (ticks == 0 && row.quiescentHeader);
        result.worlds.push_back(row);
    }
    if (auto tape = std::exchange(m_operation->constraintTape, {});
        tape && std::any_of(result.worlds.begin(), result.worlds.end(),
                            [](const auto &row) { return row.status == 0 && row.HasAcceptedOutput(); })) {
        for (auto &substep : tape->substeps)
            for (auto &buffer : substep)
                if (buffer)
                    buffer = buffer->Freeze();
        result.constraintTape = std::move(tape);
    }
    for (const auto world : m_operation->projectWorlds) {
        auto &resultWorld = result.worlds[world];
        if (resultWorld.status != 0) {
            resultWorld.projectStateInvalidated = true;
            m_projectStepFailed = true;
        }
    }
    if (m_step->JointState()) {
        uint64_t jointReadNs = 0;
        uint64_t jointTransferBytes = 0;
        const bool hadInlineJointRead = packet && m_operation->jointReactionReadIndex != SIZE_MAX;
        if (hadInlineJointRead) {
            const uint64_t readStartNs = SteadyClockNs();
            const auto count = uint64_t{m_step->ReactionJointCount()} * worldCount;
            m_latestJointStates.resize(count);
            m_latestJointValues.resize(2 * count);
            auto r0 = packet->Readback(m_operation->jointReactionReadIndex);
            auto r1 = packet->Readback(m_operation->jointReactionReadIndex + 1);
            jointTransferBytes = r0->GetByteSize() + r1->GetByteSize();
            r0->ReadInto(m_latestJointStates.data(), count * sizeof(ModelWords));
            r1->ReadInto(m_latestJointValues.data(), 2 * count * sizeof(ModelVector));
            const uint64_t readEndNs = SteadyClockNs();
            jointReadNs = readEndNs >= readStartNs ? readEndNs - readStartNs : 0;
        }
        const uint64_t decodeStartNs = SteadyClockNs();
        result.DecodeJointReactions(m_latestJointStates, m_latestJointValues, result.IsFixed() ? &enabled : nullptr);
        m_latestJointReactions = result.m_jointReactions;
        const uint64_t decodeEndNs = SteadyClockNs();
        if (hadInlineJointRead) {
            uint64_t activeReactions = 0;
            for (const auto &vec : result.m_jointReactions)
                activeReactions += vec.size();
            RecordReadbackStats(InxPhyGpuReadbackPurpose::JointStateReactions, 1, 0, jointTransferBytes,
                                activeReactions * sizeof(PhysicsJointReaction), 0, 0, jointReadNs,
                                decodeEndNs >= decodeStartNs ? decodeEndNs - decodeStartNs : 0);
        }
    }
    for (uint32_t world = 0; world < worldCount; ++world) {
        const auto &state = result.worlds[world];
        if (!state.CanRetryFromAcceptedState())
            continue;
        if (result.m_capacityState.empty())
            result.m_capacityState.resize(worldCount);
        auto &ranges = result.m_capacityState[world];
        ranges = m_step->SnapshotRanges(world, true);
        // Capture the accepted value at this receipt, before publishing the
        // batch releases a shared runtime to another world's admitted work.
        for (auto &range : ranges)
            range.buffer = range.buffer->Freeze();
    }
    if (auto seal = std::exchange(m_operation->sealFixedOutput, {});
        seal && std::any_of(result.worlds.begin(), result.worlds.end(),
                            [](const auto &world) { return world.HasAcceptedOutput(); }))
        seal(result.submission);
    const auto &motion = m_operation->fixedMotion;
    if (motion && packet) {
        auto &words = m_operation->fixedMotionWords;
        uint64_t motionReadNs = m_operation->fixedMotionReadNs;
        if (words.empty()) {
            const uint64_t readStartNs = SteadyClockNs();
            words.swap(motion->readbackScratch);
            motion->motion.ReadWords(packet, words);
            const uint64_t readEndNs = SteadyClockNs();
            motionReadNs = readEndNs >= readStartNs ? readEndNs - readStartNs : 0;
        }
        const uint64_t decodeStartNs = SteadyClockNs();
        result.observedFields = motion->fields;
        result.m_observedMotion = motion->motion.Decode(words);
        words.swap(motion->readbackScratch);
        result.m_observedMotionRanges.resize(result.worlds.size());
        for (const auto &range : motion->ranges)
            if (result.worlds[range.world].HasAcceptedOutput())
                result.m_observedMotionRanges[range.world] = {range.first, range.count};
        m_latestObservedFields = result.observedFields;
        m_latestObservedMotion = result.m_observedMotion;
        m_latestObservedRanges = result.m_observedMotionRanges;
        const uint64_t decodeEndNs = SteadyClockNs();
        const uint64_t summaryDeduct = motion->motion.PacksFixedStatus() ? 12u : 0u;
        const uint64_t motionTransfer = m_operation->fixedMotionTransferBytes >= summaryDeduct
                                            ? m_operation->fixedMotionTransferBytes - summaryDeduct
                                            : 0u;
        RecordReadbackStats(InxPhyGpuReadbackPurpose::ObservedMotion, 1, 0, motionTransfer,
                            result.m_observedMotion.size() * sizeof(PhysicsBodyMotionState), 0, 0, motionReadNs,
                            decodeEndNs >= decodeStartNs ? decodeEndNs - decodeStartNs : 0);
    } else if (quiescentHeader && m_latestObservedRanges.size() == result.worlds.size()) {
        result.observedFields = m_latestObservedFields;
        result.m_observedMotion = m_latestObservedMotion;
        result.m_observedMotionRanges = m_latestObservedRanges;
    } else if (!quiescentHeader) {
        m_latestObservedMotion.clear();
        m_latestObservedRanges.clear();
    }
    const auto &jplan = m_operation->fixedJoints;
    if (jplan && !jplan->rows.empty() && packet) {
        const uint64_t readStartNs = SteadyClockNs();
        const auto readback = packet->Readback(jplan->readbackIndex);
        std::vector<PhysicsGpuJointMotion> rawJoints(jplan->rows.size());
        const uint64_t rawBytes = rawJoints.size() * sizeof(PhysicsGpuJointMotion);
        readback->ReadInto(rawJoints.data(), rawBytes);
        const uint64_t readEndNs = SteadyClockNs();
        result.m_observedJoints.resize(jplan->rows.size());
        for (size_t i = 0; i < jplan->rows.size(); ++i)
            result.m_observedJoints[i] = {jplan->jointIds[i], rawJoints[i]};
        result.m_observedJointRanges.resize(result.worlds.size());
        for (const auto &range : jplan->ranges)
            if (result.worlds[range.world].HasAcceptedOutput())
                result.m_observedJointRanges[range.world] = {range.first, range.count};
        m_latestObservedJoints = result.m_observedJoints;
        m_latestObservedJointRanges = result.m_observedJointRanges;
        const uint64_t decodeEndNs = SteadyClockNs();
        RecordReadbackStats(InxPhyGpuReadbackPurpose::ObservedJoints, 1, 0, readback->GetByteSize(), rawBytes, 0, 0,
                            readEndNs >= readStartNs ? readEndNs - readStartNs : 0,
                            decodeEndNs >= readEndNs ? decodeEndNs - readEndNs : 0);
    } else if (quiescentHeader && m_latestObservedJointRanges.size() == result.worlds.size()) {
        result.m_observedJoints = m_latestObservedJoints;
        result.m_observedJointRanges = m_latestObservedJointRanges;
    } else if (!quiescentHeader) {
        m_latestObservedJoints.clear();
        m_latestObservedJointRanges.clear();
    }
    if (auto pplan = std::exchange(m_operation->fixedParticles, {});
        pplan && packet && pplan->worldRow < result.worlds.size() &&
        result.worlds[pplan->worldRow].HasAcceptedOutput()) {
        const uint64_t readStartNs = SteadyClockNs();
        auto stationary = pplan->stationaryWork.TryFinishInline(*packet);
        auto movingPrior = pplan->hasPriorMoving ? pplan->priorMovingWork.TryFinishInline(*packet) : nullptr;
        auto movingSticky = pplan->hasStickyMoving ? pplan->stickyMovingWork.TryFinishInline(*packet) : nullptr;
        auto movingStickyAlt =
            pplan->hasStickyMovingAlt ? pplan->stickyMovingAltWork.TryFinishInline(*packet) : nullptr;
        const uint64_t readEndNs = SteadyClockNs();
        const uint64_t acceptedCount = uint64_t(stationary != nullptr) + uint64_t(movingPrior != nullptr) +
                                       uint64_t(movingSticky != nullptr) + uint64_t(movingStickyAlt != nullptr);
        const uint64_t plannedCount = 1u + uint64_t(pplan->hasPriorMoving) + uint64_t(pplan->hasStickyMoving) +
                                      uint64_t(pplan->hasStickyMovingAlt);
        const uint64_t payloadEst = plannedCount ? (pplan->inlineTransferBytes * acceptedCount) / plannedCount : 0u;
        RecordReadbackStats(InxPhyGpuReadbackPurpose::ParticleInline, 1, 0, pplan->inlineTransferBytes, payloadEst, 0,
                            0, readEndNs >= readStartNs ? readEndNs - readStartNs : 0);
        if (stationary || movingPrior || movingSticky || movingStickyAlt) {
            auto pre = std::make_shared<InxPhyGpuFixedPublication::PrecomputedParticleCollisions>();
            pre->scene = pplan->scene;
            pre->priorPublication = pplan->priorPublication;
            pre->stickyBase = pplan->stickyBase;
            pre->stickyBaseAlt = pplan->stickyBaseAlt;
            pre->movingFromPriorPub = std::move(movingPrior);
            pre->movingFromSticky = std::move(movingSticky);
            pre->movingFromStickyAlt = std::move(movingStickyAlt);
            pre->stationary = std::move(stationary);
            result.precomputedParticles = std::move(pre);
        }
    }
    if (m_operation->captureContacts && !quiescentHeader) {
        result.contacts.resize(worldCount * result.substeps);
        if (m_step->HasContactReports() && packet) {
            const uint64_t readStartNs = SteadyClockNs();
            const bool packedStatus = motion && motion->motion.PacksFixedStatus();
            const auto statusReads = m_operation->host || (m_step->FixedStatus() && !packedStatus) ? 1u : 0u;
            const auto countReadIndex = m_operation->fixedOutputReadCount + statusReads;
            auto receipt = packet->Readback(countReadIndex);
            auto inlineReceipt = packet->Readback(countReadIndex + 1);
            const uint64_t inlineTransferBytes = receipt->GetByteSize() + inlineReceipt->GetByteSize();
            const auto counts = receipt->GetData();
            std::vector<uint32_t> acceptedCounts(result.contacts.size());
            uint64_t acceptedTotal = 0;
            for (size_t row = 0; row < acceptedCounts.size(); ++row) {
                if (result.worlds[row % worldCount].status == 0) {
                    std::memcpy(&acceptedCounts[row], counts.data() + row * sizeof(uint32_t), sizeof(uint32_t));
                    acceptedTotal += acceptedCounts[row];
                }
            }
            std::shared_ptr<rhi::PreparedComputeBatch> next;
            uint64_t inlinePayloadRecords = 0;
            uint64_t stationaryPayloadBytes = 0;
            const uint32_t stationaryWords = m_step->ContactReportStationaryWordsPerWorld();
            if (stationaryWords != 0u && !m_operation->activeStationarySkip.empty()) {
                const size_t stationaryByteOffset = (acceptedCounts.size() + 1u) * sizeof(uint32_t);
                const size_t stationaryBytesPerWorld = size_t{stationaryWords} * sizeof(uint32_t);
                if (counts.size() >= stationaryByteOffset + worldCount * stationaryBytesPerWorld) {
                    result.stationaryReportBodies.resize(worldCount);
                    for (size_t w = 0; w < worldCount; ++w) {
                        if (w < m_operation->activeStationarySkip.size() && m_operation->activeStationarySkip[w] &&
                            result.worlds[w].status == 0) {
                            result.stationaryReportBodies[w].resize(stationaryWords);
                            std::memcpy(result.stationaryReportBodies[w].data(),
                                        counts.data() + stationaryByteOffset + w * stationaryBytesPerWorld,
                                        stationaryBytesPerWorld);
                            stationaryPayloadBytes += stationaryBytesPerWorld;
                        }
                    }
                }
            }
            if (acceptedTotal != 0 && acceptedCounts.size() == 1) {
                next = m_step->ReadSingleSliceContactReports(acceptedCounts.front(), *inlineReceipt,
                                                             result.contacts.front());
                inlinePayloadRecords = result.contacts.front().size();
            } else if (acceptedTotal == 0 && acceptedCounts.size() == 1) {
                (void)m_step->ReadSingleSliceContactReports(0u, *inlineReceipt, result.contacts.front());
            } else if (acceptedTotal != 0) {
                uint32_t inlineTotal = UINT32_MAX;
                if (counts.size() >= (acceptedCounts.size() + 1u) * sizeof(uint32_t))
                    std::memcpy(&inlineTotal, counts.data() + acceptedCounts.size() * sizeof(uint32_t),
                                sizeof(uint32_t));
                if (ContactReportReadbackPrefix::Fits(inlineTotal, inlineReceipt->GetByteSize(),
                                                      sizeof(InxPhyGpuContactReport))) {
                    std::vector<InxPhyGpuContactReport> inlineRecords(inlineTotal);
                    inlineReceipt->ReadPrefixInto(inlineRecords.empty() ? nullptr : inlineRecords.data(),
                                                  uint64_t{inlineTotal} * sizeof(InxPhyGpuContactReport));
                    for (size_t row = 0; row < acceptedCounts.size(); ++row)
                        result.contacts[row].reserve(acceptedCounts[row]);
                    for (uint32_t i = 0; i < inlineTotal; ++i) {
                        InxPhyGpuContactReport rec = inlineRecords[i];
                        const uint32_t slice = rec.identity[3] >> 16u;
                        rec.identity[3] &= 0xFFFFu;
                        if (slice < result.contacts.size() && result.worlds[slice % worldCount].status == 0) {
                            result.contacts[slice].push_back(rec);
                            ++inlinePayloadRecords;
                        }
                    }
                } else {
                    next = m_step->PrepareContactReports(acceptedCounts, inlineTotal);
                    for (size_t row = 0; row < acceptedCounts.size(); ++row)
                        result.contacts[row].resize(acceptedCounts[row]);
                }
            }
            const uint64_t readEndNs = SteadyClockNs();
            const uint64_t countMetaBytes = acceptedCounts.size() * sizeof(uint32_t) + stationaryPayloadBytes;
            RecordReadbackStats(InxPhyGpuReadbackPurpose::ContactReportsInline, 1, 0, inlineTransferBytes,
                                countMetaBytes + inlinePayloadRecords * sizeof(InxPhyGpuContactReport), 0, 0,
                                readEndNs >= readStartNs ? readEndNs - readStartNs : 0);
            if (next) {
                m_pendingPublication.emplace(std::move(result));
                m_packet = std::move(next);
                m_packetKind = Packet::Reports;
                return;
            }
        }
    }
    PrepareConsumer(std::move(result));
}

void InxPhyGpuSceneRuntime::FinishReports(const rhi::PreparedComputeBatch &packet)
{
    const uint64_t readStartNs = SteadyClockNs();
    auto result = std::exchange(m_pendingPublication, std::nullopt);
    auto readback = packet.Readback(0);
    uint64_t payloadBytes = 0;
    if (result->contacts.size() == 1) {
        auto &reports = result->contacts.front();
        const auto prefix = reports.size();
        const auto tail = static_cast<size_t>(readback->GetByteSize() / sizeof(InxPhyGpuContactReport));
        reports.resize(prefix + tail);
        payloadBytes = tail * sizeof(InxPhyGpuContactReport);
        readback->ReadInto(reports.data() + prefix, payloadBytes);
    } else {
        const auto data = readback->GetData();
        size_t offset = 0;
        for (auto &reports : result->contacts) {
            if (reports.empty())
                continue;
            const auto bytes = reports.size() * sizeof(InxPhyGpuContactReport);
            std::memcpy(reports.data(), data.data() + offset, bytes);
            offset += bytes;
        }
        payloadBytes = offset;
    }
    const uint64_t readEndNs = SteadyClockNs();
    RecordReadbackStats(InxPhyGpuReadbackPurpose::ContactReportsOverflow, 1, 1, readback->GetByteSize(), payloadBytes,
                        0, 0, readEndNs >= readStartNs ? readEndNs - readStartNs : 0);
    PrepareConsumer(std::move(*result));
}

void InxPhyGpuSceneRuntime::PrepareConsumer(InxPhyGpuFixedPublication publication)
{
    if (m_operation->integrate) {
        std::vector<std::pair<uint32_t, uint32_t>> rejected;
        for (const auto &row : m_pendingWrenchRows)
            if (publication.worlds[row.first].completedTicks == 0)
                rejected.push_back(row);
        RetainWrenches(publication, std::move(rejected));
        if (m_kinematicTargets) {
            std::shared_ptr<InxPhyGpuSceneKinematicTargets> targets;
            for (const auto &[key, target] : m_kinematicTargets->rows)
                if (publication.worlds[key.first].completedTicks == 0) {
                    if (!targets)
                        targets = std::make_shared<InxPhyGpuSceneKinematicTargets>();
                    targets->rows.emplace(key, target);
                }
            publication.m_kinematicTargets = std::move(targets);
        }
    } else {
        RetainWrenches(publication, std::move(m_operation->pendingWrenchRows));
        publication.m_kinematicTargets = std::move(m_operation->kinematicTargets);
    }
    PublicationWork work;
    if (m_operation->consumer)
        work = m_operation->consumer(publication);
    m_pendingPublication.emplace(std::move(publication));
    ContinueConsumer(std::move(work));
}

void InxPhyGpuSceneRuntime::ContinueConsumer(PublicationWork work)
{
    while (!work.packet && work.continueAfterReceipt) {
        if (work.seal)
            work.seal();
        work = work.continueAfterReceipt(*m_pendingPublication);
    }
    if (work.packet) {
        m_packet = std::move(work.packet);
        m_sealConsumer = std::move(work.seal);
        m_continueConsumer = std::move(work.continueAfterReceipt);
        m_packetKind = Packet::Consumer;
    } else {
        if (work.seal)
            work.seal();
        auto publication = std::exchange(m_pendingPublication, std::nullopt);
        PublishCompleted(std::move(*publication));
    }
}

void InxPhyGpuSceneRuntime::PublishCompleted(InxPhyGpuFixedPublication publication)
{
    INX_CCD_DIAG("physics_publish serial=%llu worlds=%zu", (unsigned long long)publication.submission.serial,
                 publication.worlds.size());
    for (const auto &completion : m_operation->targetCompletions)
        if (!m_operation->integrate || publication.worlds[completion.world].completedTicks != 0)
            CompleteAuthoredTarget(completion.target, completion.channel);
    if (m_operation->integrate && m_operation->kinematicTargets)
        for (const auto &[key, target] : m_operation->kinematicTargets->rows)
            if (publication.worlds[key.first].completedTicks != 0)
                for (size_t channel = 0; channel < target.targets.size(); ++channel)
                    CompleteAuthoredTarget(target.targets[channel], static_cast<uint8_t>(1u << channel));
    if (m_operation->integrate) {
        const auto &enabled = FixedEnabledWorlds();
        if (m_stationaryReportPrimed.size() != publication.worlds.size())
            m_stationaryReportPrimed.assign(publication.worlds.size(), false);
        for (size_t i = 0; i < publication.worlds.size(); ++i) {
            if (enabled[i] && publication.worlds[i].HasAcceptedOutput()) {
                m_acceptedWorlds[i] = publication.worlds[i];
                if (!m_operation->captureContacts)
                    m_stationaryReportPrimed[i] = false;
                else if (!publication.IsQuiescentSkipped())
                    m_stationaryReportPrimed[i] =
                        publication.worlds[i].status == 0 && m_operation->canPrimeStationaryReports;
            } else if (enabled[i]) {
                m_stationaryReportPrimed[i] = false;
            }
        }
        if (!m_operation->enabledWorldUpdate.empty()) {
            m_enabledWorlds = std::move(m_operation->enabledWorldUpdate);
            m_enabledWorldCount = m_operation->activeWorlds;
        }
    }
    for (const auto &input : m_operation->fixedInputs)
        m_activeFixedInputs[input.world] = input.value;
    m_poseTargets = publication.m_poseTargets;
    m_kinematicTargets = publication.m_kinematicTargets;
    m_pendingWrenchRows = publication.m_pendingWrenchRows;
    m_operation.reset();
    m_publication.emplace(std::move(publication));
}

FrameWorkWaitResult InxPhyGpuSceneRuntime::WaitForSubmittedReceipt(uint64_t nanoseconds)
{
    if (!m_receipt)
        return FrameWorkWaitResult::Blocked;
    if (m_receipt->ready)
        return FrameWorkWaitResult::Progress;
    const uint64_t waitStartNs = SteadyClockNs();
    const bool done = m_host.Queue().WaitFor(m_receipt->completion.GetSubmission(), nanoseconds);
    const uint64_t waitEndNs = SteadyClockNs();
    const uint64_t waitNs = waitEndNs >= waitStartNs ? waitEndNs - waitStartNs : 0;
    if (m_receipt->fixedTicks) {
        m_submissionTiming.waitNs += waitNs;
        if (done && !m_submissionTiming.observedNs)
            m_submissionTiming.observedNs = waitEndNs;
    }
    if (waitNs != 0) {
        switch (m_receipt->kind) {
        case Packet::Fixed:
            RecordReadbackStats(InxPhyGpuReadbackPurpose::FixedSummary, 0, 0, 0, 0, waitNs, 0, 0);
            break;
        case Packet::FixedStatusDetails:
            RecordReadbackStats(InxPhyGpuReadbackPurpose::FixedStatusDetails, 0, 0, 0, 0, waitNs, 0, 0);
            break;
        case Packet::Reports:
            RecordReadbackStats(InxPhyGpuReadbackPurpose::ContactReportsOverflow, 0, 0, 0, 0, waitNs, 0, 0);
            break;
        case Packet::Consumer:
            RecordReadbackStats(InxPhyGpuReadbackPurpose::ConsumerContinuation, 0, 0, 0, 0, waitNs, 0, 0);
            break;
        case Packet::Preserve:
            RecordReadbackStats(InxPhyGpuReadbackPurpose::StagingPreserve, 0, 0, 0, 0, waitNs, 0, 0);
            break;
        default:
            break;
        }
    }
    return done ? FrameWorkWaitResult::Progress : FrameWorkWaitResult::Waiting;
}

FrameWorkWaitResult InxPhyGpuSceneRuntime::WaitForProgress(uint64_t nanoseconds)
{
    if (m_receipt)
        return WaitForSubmittedReceipt(nanoseconds);
    if (m_packet && m_packet->RequiresPreparation())
        if (const auto moved = m_packet->WaitForPreparation(nanoseconds))
            return *moved ? FrameWorkWaitResult::Progress : FrameWorkWaitResult::Waiting;
    // Staging can be full even when the queue still has free submission slots.
    if (m_initializing)
        return m_host.Queue().WaitFor(m_initializing->completion.GetSubmission(), nanoseconds)
                   ? FrameWorkWaitResult::Progress
                   : FrameWorkWaitResult::Waiting;
    const auto ticket = m_host.Queue().GetCapacityPredecessor();
    if (ticket.IsValid())
        return m_host.Queue().WaitFor(ticket, nanoseconds) ? FrameWorkWaitResult::Progress
                                                           : FrameWorkWaitResult::Waiting;
    return FrameWorkWaitResult::Blocked;
}

void InxPhyGpuSceneRuntime::RethrowFailure() const
{
    if (m_failure)
        std::rethrow_exception(m_failure);
}

void InxPhyGpuSceneRuntime::Retire() noexcept
{
    m_retiring = true;
    m_operation.reset();
    m_initialPublication.reset();
    m_publication.reset();
    m_pendingPublication.reset();
    m_failedFixedPacket.reset();
    m_sealConsumer = {};
    m_continueConsumer = {};
    if (m_packet && !m_packet->GetSubmission().IsValid()) {
        m_packet->Cancel();
        m_packet.reset();
    }
    if (m_preservation && !m_preservation->GetSubmission().IsValid()) {
        m_preservation->Cancel();
        m_preservation.reset();
    }
    // Fixed may have been cancelled before it acquired a submission slot.
    if (m_initializing && !m_receipt) {
        m_receipt.emplace(std::move(*m_initializing));
        m_initializing.reset();
    }
    ++m_generation;
}

bool InxPhyGpuSceneRuntime::CanRetire() const noexcept
{
    return !m_packet && !m_preservation && !m_receipt && !m_initializing;
}

InxPhyGpuSceneRuntime::WorldStateSnapshot InxPhyGpuSceneRuntime::CaptureWorldSnapshot(uint64_t worldId)
{
    static std::atomic<uint64_t> s_nextSnapshotId{1};
    if (m_operation || m_packet || m_pendingPublication || m_initialPublication || m_publication || m_retiring ||
        m_failure)
        throw std::logic_error("GPU snapshots require a consumed completed publication");
    const auto world = EnrolledRow(worldId);
    if (m_kinematicTargets)
        for (const auto &[key, target] : m_kinematicTargets->rows)
            if (key.first == world)
                throw std::logic_error("GPU snapshots require queued authored movement to finish its fixed step");
    WorldStateSnapshot result;
    result.snapshotId = s_nextSnapshotId.fetch_add(1, std::memory_order_relaxed);
    result.topologyGeneration = m_layout->worlds[world].topologyGeneration;
    result.solverLayout = m_solverLayout;
    result.fixedInput = m_activeFixedInputs[world];
    std::vector<rhi::ComputeBufferUpdate> updates;
    AppendQuiescentClockSync(updates);
    if (!updates.empty()) {
        (void)rhi::SubmitComputeBatchAndRead(m_host, std::move(updates), {}, {});
        AcceptQuiescentClockSync();
    }
    result.state = m_step->CaptureWorldState(world);
    const auto clock = ReadWorldHeader(result.state.back().data());
    result.clockSeconds = WorldHeaderTime(clock);
    // An explicit snapshot already reads the authoritative device clock.
    auto &accepted = m_acceptedWorlds[world];
    accepted.clockSeconds = result.clockSeconds;
    accepted.solverStep = clock[2];
    accepted.clockOnDevice = false;
    for (const auto &[row, body] : m_pendingWrenchRows)
        if (row == world)
            result.pendingWrenchBodies.push_back(body);
    if (m_poseTargets && m_poseTargets->worlds[world])
        for (const auto &[joint, rotation] : *m_poseTargets->worlds[world])
            result.poseTargets.push_back({joint, rotation});
    return result;
}

void InxPhyGpuSceneRuntime::ValidateWorldSnapshot(uint64_t worldId, const WorldStateSnapshot &snapshot) const
{
    if (m_operation || m_packet || m_pendingPublication || m_initialPublication || m_publication || m_retiring ||
        m_failure)
        throw std::logic_error("GPU snapshot restore requires a consumed completed publication");
    const auto world = EnrolledRow(worldId);
    if (snapshot.topologyGeneration != m_layout->worlds[world].topologyGeneration)
        throw std::invalid_argument("GPU snapshot physical layout generation has changed");
    if (!(snapshot.solverLayout == m_solverLayout))
        throw std::invalid_argument("GPU snapshot solver capacity or substeps have changed");
    m_step->ValidateWorldState(world, snapshot.state);
    for (const auto body : snapshot.pendingWrenchBodies)
        if (body >= m_bodyCount)
            throw std::invalid_argument("GPU snapshot has an invalid pending wrench body");
    for (const auto &target : snapshot.poseTargets)
        if (!m_layout->worlds[world].joints.count(target.jointId))
            throw std::invalid_argument("GPU snapshot joint target topology has changed");
}

InxPhyGpuFixedPublication InxPhyGpuSceneRuntime::RestoreWorldSnapshot(uint64_t worldId,
                                                                      const WorldStateSnapshot &snapshot)
{
    auto pub = RestoreWorldSnapshotsBatch({WorldSnapshotRestoreItem{worldId, 0, &snapshot}});
    return *pub;
}

std::shared_ptr<const InxPhyGpuFixedPublication>
InxPhyGpuSceneRuntime::RestoreWorldSnapshotsBatch(const std::vector<WorldSnapshotRestoreItem> &items)
{
    if (items.empty())
        return {};
    std::vector<InxPhyGpuStep::SnapshotBatchEntry> stepEntries;
    stepEntries.reserve(items.size());
    for (const auto &item : items) {
        if (!item.snapshot)
            throw std::invalid_argument("GPU snapshot batch item has null snapshot");
        ValidateWorldSnapshot(item.worldId, *item.snapshot);
        stepEntries.push_back(
            {EnrolledRow(item.worldId), item.maskIndex, item.snapshot->snapshotId, &item.snapshot->state});
    }
    const auto ticket = m_step->RestoreWorldsBatch(stepEntries);

    auto poses = m_poseTargets ? std::make_shared<InxPhyGpuScenePoseTargets>(*m_poseTargets)
                               : std::make_shared<InxPhyGpuScenePoseTargets>();
    poses->worlds.resize(m_layout->worlds.size());
    auto nextKinematic =
        m_kinematicTargets ? std::make_shared<InxPhyGpuSceneKinematicTargets>(*m_kinematicTargets) : nullptr;
    for (size_t idx = 0; idx < items.size(); ++idx) {
        const auto world = stepEntries[idx].world;
        const auto &snapshot = *items[idx].snapshot;
        auto &accepted = m_acceptedWorlds[world];
        const auto header = ReadWorldHeader(snapshot.state.back().data());
        accepted.clockSeconds = WorldHeaderTime(header);
        accepted.solverStep = header[2];
        accepted.quiescentHeader = false;
        accepted.clockOnDevice = false;
        accepted.status = 0;
        accepted.completedTicks = 0;
        if (world < m_stationaryReportPrimed.size())
            m_stationaryReportPrimed[world] = false;
        m_activeFixedInputs[world] = snapshot.fixedInput;

        auto targets = std::make_shared<InxPhyGpuScenePoseTargets::World>();
        for (const auto &target : snapshot.poseTargets)
            targets->emplace(target.jointId, target.rotation);
        poses->worlds[world] = targets->empty() ? nullptr : std::move(targets);

        if (nextKinematic) {
            for (auto it = nextKinematic->rows.begin(); it != nextKinematic->rows.end();) {
                if (it->first.first != world) {
                    ++it;
                    continue;
                }
                for (size_t channel = 0; channel < it->second.targets.size(); ++channel)
                    CompleteAuthoredTarget(it->second.targets[channel], static_cast<uint8_t>(1u << channel));
                it = nextKinematic->rows.erase(it);
            }
        }
        m_pendingWrenchRows.erase(std::remove_if(m_pendingWrenchRows.begin(), m_pendingWrenchRows.end(),
                                                 [world](const auto &row) { return row.first == world; }),
                                  m_pendingWrenchRows.end());
        for (const auto body : snapshot.pendingWrenchBodies)
            m_pendingWrenchRows.emplace_back(world, body);
    }
    std::sort(m_pendingWrenchRows.begin(), m_pendingWrenchRows.end());
    m_poseTargets = std::move(poses);
    if (nextKinematic)
        m_kinematicTargets = nextKinematic->rows.empty() ? nullptr : std::move(nextKinematic);

    m_quiescentStreak = 0;
    m_latestObservedMotion.clear();
    m_latestObservedRanges.clear();
    m_latestObservedJoints.clear();
    m_latestObservedJointRanges.clear();
    auto publication = CapturePublication(ticket);
    publication.worlds = m_acceptedWorlds;
    if (m_step->JointState()) {
        publication.m_hasUnreadRestoredJoints = true;
        RememberRestoredJointState(publication);
    }
    m_restoredJointSnapshot.reset();
    publication.m_kinematicTargets = m_kinematicTargets;
    RetainWrenches(publication, m_pendingWrenchRows);
    return std::make_shared<const InxPhyGpuFixedPublication>(std::move(publication));
}

std::shared_ptr<const InxPhyGpuFixedPublication>
InxPhyGpuSceneRuntime::RestoreWorldSnapshotsDeviceMask(const std::shared_ptr<rhi::ComputeBuffer> &maskBuffer,
                                                       uint64_t maskByteOffset, uint32_t maskMode,
                                                       const std::vector<WorldSnapshotRestoreItem> &items)
{
    if (items.empty())
        return {};
    std::vector<InxPhyGpuStep::SnapshotBatchEntry> stepEntries;
    stepEntries.reserve(items.size());
    std::vector<rhi::ComputeBufferUpdate> uploads;
    auto pendingWrenches = m_pendingWrenchRows;
    for (const auto &item : items) {
        if (!item.snapshot)
            throw std::invalid_argument("GPU snapshot batch item has null snapshot");
        ValidateWorldSnapshot(item.worldId, *item.snapshot);
        const auto world = EnrolledRow(item.worldId);
        stepEntries.push_back(
            {world, item.maskIndex, item.snapshot->snapshotId, &item.snapshot->state, &item.participantRanges});
        uploads.insert(uploads.end(), item.participantUploads.begin(), item.participantUploads.end());
        for (const auto body : item.snapshot->pendingWrenchBodies)
            pendingWrenches.emplace_back(world, body);
    }
    // Either pending row may survive. Body controls skip candidates whose device wrench is zero.
    std::sort(pendingWrenches.begin(), pendingWrenches.end());
    pendingWrenches.erase(std::unique(pendingWrenches.begin(), pendingWrenches.end()), pendingWrenches.end());
    AppendQuiescentClockSync(uploads);
    const auto ticket =
        m_step->RestoreWorldsDeviceMask(maskBuffer, maskByteOffset, maskMode, stepEntries, std::move(uploads));
    AcceptQuiescentClockSync();
    m_pendingWrenchRows = std::move(pendingWrenches);
    for (const auto &entry : stepEntries) {
        auto &accepted = m_acceptedWorlds[entry.world];
        accepted.clockOnDevice = true;
        accepted.status = 0;
        accepted.completedTicks = 0;
        if (entry.world < m_stationaryReportPrimed.size())
            m_stationaryReportPrimed[entry.world] = false;
    }
    m_quiescentStreak = 0;
    m_latestObservedMotion.clear();
    m_latestObservedRanges.clear();
    m_latestObservedJoints.clear();
    m_latestObservedJointRanges.clear();
    auto publication = CapturePublication(ticket);
    publication.worlds = m_acceptedWorlds;
    publication.m_kinematicTargets = m_kinematicTargets;
    RetainWrenches(publication, m_pendingWrenchRows);
    if (publication.m_jointState) {
        publication.m_jointState = publication.m_jointState->Freeze();
        publication.m_jointReaction = publication.m_jointReaction->Freeze();
        publication.m_hasUnreadRestoredJoints = true;
    }
    auto restored = std::make_shared<const InxPhyGpuFixedPublication>(std::move(publication));
    if (restored->HasRestoredJointState())
        m_restoredJointSnapshot = restored;
    return restored;
}

} // namespace infernux::physics::inxphygpu
