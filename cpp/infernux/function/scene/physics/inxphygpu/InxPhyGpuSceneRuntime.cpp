// SPDX-FileCopyrightText: 2026 Infernux contributors
// SPDX-License-Identifier: Apache-2.0

#include "InxPhyGpuSceneRuntime.h"
#include "../../GameObject.h"
#include "../../Rigidbody.h"
#include "../PhysicsParticipant.h"
#include "../PhysicsWorld.h"
#include "InxPhyGpuContactPublication.h"

#include <algorithm>
#include <cmath>
#include <core/config/EngineConfig.h>
#include <cstring>
#include <map>
#include <set>
#include <stdexcept>
#include <unordered_map>

namespace infernux::physics::inxphygpu
{

struct InxPhyGpuSceneLayout
{
    struct World
    {
        std::vector<InxPhyGpuRegisteredBody> bodies; // Device row, including world row zero.
        std::unordered_map<uint32_t, uint32_t> rows;
        std::unordered_map<uint64_t, InxPhyGpuSceneJointBinding> joints;

        [[nodiscard]] std::optional<uint32_t> BodyRow(uint32_t bodyId) const
        {
            const auto found = rows.find(bodyId);
            return found == rows.end() ? std::nullopt : std::make_optional(found->second);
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
    std::vector<World> worlds;
    std::vector<std::vector<std::pair<uint32_t, uint32_t>>> colliderGeometry; // Body row, collider order.
    std::unordered_map<uint64_t, uint32_t> worldRows;
    std::vector<Geometry> geometries;
    std::vector<std::vector<PhysicsGpuBoxAuthor>> boxes;
    std::vector<PhysicsGpuMotionBinding> motion;
    std::vector<Drive> drive;
    uint32_t jointParameterStride = 0;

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
        const auto range = colliderGeometry[*row][surface - surfaces.begin()];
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
};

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
    auto binding = layout->motion[*row];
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
    if (world.identity.simulationEpoch != identity.simulationEpoch ||
        world.identity.fixedStepIndex != identity.fixedStepIndex)
        return std::nullopt;
    return found->second;
}

uint32_t InxPhyGpuFixedPublication::WorldRow(uint64_t worldId) const
{
    return m_layout->WorldRow(worldId);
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
        auto &binding = result.bodies.emplace_back(m_layout->motion[*row]);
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
        for (const auto &box : m_layout->boxes[*row])
            if (includeTriggers || !box.trigger)
                result.boxes.push_back({*row, static_cast<uint32_t>(index), box});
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
    if (contacts.size() != size_t{substeps} * worlds.size())
        throw std::logic_error("Accepted inxphygpu step does not carry the requested contact reports");
    const auto &layout = m_layout->worlds[world];
    const std::function<PhysicsContactPublication::Endpoint(uint32_t)> resolve = [&](uint32_t geometry) {
        const auto &shape = m_layout->geometries.at(geometry);
        const auto &body = layout.bodies[shape.body];
        const auto &surface = body.surfaces.at(shape.surface);
        return PhysicsContactPublication::Endpoint{body.bodyId,        shape.subshape, surface.colliderId,
                                                   surface.generation, surface.target, body.bodyTarget};
    };
    destination.Publish(fixed.identity, policy, substeps, [&](uint32_t substep) {
        auto &reports = contacts[size_t{substep} * worlds.size() + world];
        return DecodeInxPhyGpuContactFrame(std::move(reports), resolve, policy);
    });
}

std::vector<InxPhyGpuHostBody> InxPhyGpuSceneBodyRead::ReadHostBodies() const
{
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
        state.friction = leaf.material[0];
        state.bounciness = leaf.material[1];
        state.frictionCombine = static_cast<uint32_t>(leaf.material[2]);
        state.bounceCombine = static_cast<uint32_t>(leaf.material[3]);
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
                                             const std::vector<const InxPhyGpuFixedPublication *> &predecessors)
    : m_work(work), m_host(host), m_target(target), m_bodyCount(scene.model.dimensions.state[2]),
      m_contactReportsConfigured(contactReports), m_collisionCapacity(collisionCapacity), m_solver(solver),
      m_commandCapacity(commandCapacity), m_rayLayout(rayLayout), m_capacityBodyRows(m_bodyCount),
      m_capacityGeometryRows(scene.model.geometries.size())
{
    if (worlds.empty() || commandCapacity == 0)
        throw std::invalid_argument("inxphygpu scene requires worlds and a body command capacity");
    if (!predecessors.empty() && predecessors.size() != worlds.size())
        throw std::invalid_argument("inxphygpu predecessor table must follow the destination world order");
    const auto predecessor = [&](size_t world) { return predecessors.empty() ? nullptr : predecessors[world]; };
    auto layout = std::make_shared<InxPhyGpuSceneLayout>();
    if (!scene.model.sceneJoints.empty())
        layout->jointParameterStride = scene.model.sceneJoints.front()[1];
    layout->worlds.reserve(worlds.size());
    layout->worldRows.reserve(worlds.size());
    m_acceptedWorlds.reserve(worlds.size());
    layout->geometries.reserve(scene.geometries.size());
    layout->colliderGeometry.resize(m_bodyCount);
    for (const auto &body : scene.bodies)
        layout->colliderGeometry[body.bodyRow].resize(body.surfaceCount, {NoModelIndex, 0});
    layout->boxes.resize(m_bodyCount);
    layout->motion.reserve(m_bodyCount);
    layout->drive.resize(m_bodyCount);
    for (uint32_t row = 0; row < m_bodyCount; ++row) {
        const auto &body = scene.model.bodies[row];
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
        auto &range = layout->colliderGeometry[body][geometry.surface];
        range.first = std::min(range.first, row);
        range.second = row + 1;
        if (shape.indices[1] != Box)
            continue;
        const auto &origin = shape.pose.position;
        const auto &center = scene.model.bodies[body].inertiaPose.position;
        const auto &rotation = shape.pose.rotation;
        const auto &size = scene.collision.shapes[row].size;
        layout->boxes[body].push_back({{origin[0] - center[0], origin[1] - center[1], origin[2] - center[2]},
                                       {rotation[0], rotation[1], rotation[2], rotation[3]},
                                       {size[0], size[1], size[2]},
                                       geometry.collider.friction,
                                       geometry.collider.bounciness,
                                       geometry.surface,
                                       geometry.collider.trigger});
    }
    std::vector<const InxPhyGpuWorldInitialState *> initialWorlds;
    initialWorlds.reserve(worlds.size());
    for (auto &source : worlds) {
        initialWorlds.push_back(source.initial.get());
        const auto worldRow = static_cast<uint32_t>(layout->worlds.size());
        if (source.bodies.size() != scene.bodies.size() || !layout->worldRows.emplace(source.worldId, worldRow).second)
            throw std::invalid_argument("inxphygpu scene world does not match its shared model");
        InxPhyGpuSceneLayout::World world{std::vector<InxPhyGpuRegisteredBody>(m_bodyCount), {}, {}};
        world.rows.reserve(source.bodies.size());
        for (size_t index = 0; index < source.bodies.size(); ++index) {
            auto &binding = source.bodies[index];
            const auto &authored = scene.bodies[index];
            const auto row = authored.bodyRow;
            if (binding.bodyId == UINT32_MAX || !world.rows.emplace(binding.bodyId, row).second)
                throw std::invalid_argument("Duplicate or invalid inxphygpu scene body identity");
            if (!binding.surfaces.empty() && binding.surfaces.size() != authored.surfaceCount)
                throw std::invalid_argument("inxphygpu scene collider identities must match the shared model");
            world.bodies[row] = std::move(binding);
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
            const auto [source, inserted] = sources.emplace(previous, handoff.sources.size());
            if (inserted)
                handoff.sources.push_back(
                    {previous->bodyStates, previous->m_pendingWrenches, {}, previous->m_jointParameters, {}});
            auto &addresses = handoff.sources[source->second].addresses;
            addresses.push_back(static_cast<uint32_t>(next));
            const auto first = addresses.size();
            addresses.resize(first + m_bodyCount, NoModelIndex);
            const uint64_t header = 5 * uint64_t{previous->bodiesPerWorld} * previous->worlds.size();
            accepted = prior;
            accepted.status = 0;
            accepted.attemptedFixedStepIndex = 0;
            if (prior.quiescentHeader) {
                addresses[first] = NoModelIndex;
                handoff.worldClocks.push_back({static_cast<uint32_t>(next), prior.clockSeconds,
                                               static_cast<uint32_t>(prior.identity.fixedStepIndex)});
            } else {
                addresses[first] = static_cast<uint32_t>(header + old->second);
            }
            const auto &oldWorld = previous->m_layout->worlds[old->second];
            auto &anchorCopies = handoff.sources[source->second].worldAnchorCopies;
            for (const auto &[id, joint] : layout->worlds[next].joints) {
                if (joint.worldAnchorOffset == NoModelIndex)
                    continue;
                const auto oldJoint = oldWorld.joints.find(id);
                if (oldJoint != oldWorld.joints.end() && oldJoint->second.worldAnchorOffset != NoModelIndex)
                    anchorCopies.push_back(
                        {old->second * previous->m_layout->jointParameterStride + oldJoint->second.worldAnchorOffset,
                         static_cast<uint32_t>(next) * layout->jointParameterStride + joint.worldAnchorOffset});
            }
            for (const auto &[id, row] : layout->worlds[next].rows) {
                const auto &body = layout->worlds[next].bodies[row];
                const auto oldRow = oldWorld.BodyRow(id);
                if (!oldRow || !body.actor.IsValid() || body.actor != oldWorld.bodies[*oldRow].actor ||
                    body.bodyTarget.GetComponent() != oldWorld.bodies[*oldRow].bodyTarget.GetComponent() ||
                    layout->drive[row] != previous->m_layout->drive[*oldRow])
                    continue;
                addresses[first + row] = 5 * (old->second * previous->bodiesPerWorld + *oldRow);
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
                        m_reboundTargets.push_back(it->second.targets);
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
    m_packet = std::move(prepared.initialize);
    const auto observe = [this] { Observe(); };
    m_source = m_work.AddSource({observe, observe, [this] { return Describe(); },
                                 [this](bool gpu, uint64_t token) {
                                     try {
                                         return Advance(gpu, token);
                                     } catch (...) {
                                         Retire();
                                         throw;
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

void InxPhyGpuSceneRuntime::WithdrawWorld(uint64_t worldId) noexcept
{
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

std::shared_ptr<InxPhyGpuSceneRuntime> InxPhyGpuSceneRuntime::Rebuild(const InxPhyGpuSceneSetup &setup,
                                                                      const InxPhyGpuFixedPublication &previous,
                                                                      PhysicsFixedInputs input, uint32_t substeps) const
{
    if (previous.m_layout != m_layout)
        throw std::invalid_argument("inxphygpu topology replacement requires its accepted publication");
    const auto grow = [](uint32_t capacity, uint64_t current, uint64_t count) {
        current = std::max(uint64_t{1}, current);
        const auto scaled = uint64_t{capacity} * std::max(current, count);
        const auto next = scaled / current + (scaled % current != 0);
        if (next > UINT32_MAX)
            throw std::length_error("inxphygpu scene capacity exceeds its device index range");
        return static_cast<uint32_t>(next);
    };
    const auto geometries = setup.model->geometries.size();
    const auto bodies = uint64_t{setup.model->model.dimensions.state[2]};
    const auto scale = [&](uint32_t capacity) { return grow(capacity, m_capacityGeometryRows, geometries); };
    InxPhyGpuCollisionCapacity collision{scale(m_collisionCapacity.candidatesPerWorld),
                                         scale(m_collisionCapacity.contactsPerWorld)};
    auto solver = m_solver;
    solver.rowsPerWorld = scale(solver.rowsPerWorld);
    solver.columnsPerWorld = scale(solver.columnsPerWorld);
    const auto commandCapacity = grow(m_commandCapacity, m_capacityBodyRows, bodies);
    auto host = m_host;
    auto replacement = std::make_shared<InxPhyGpuSceneRuntime>(
        m_work, host, m_target, *setup.model, std::vector<InxPhyGpuRegisteredWorld>{setup.world}, input.duration,
        ModelVector{input.gravity.x, input.gravity.y, input.gravity.z}, collision, solver, commandCapacity,
        m_contactReportsConfigured, substeps, m_rayLayout, std::vector<const InxPhyGpuFixedPublication *>{&previous});
    replacement->m_capacityGeometryRows = std::max(m_capacityGeometryRows, uint64_t{geometries});
    replacement->m_capacityBodyRows = std::max(m_capacityBodyRows, bodies);
    return replacement;
}

uint32_t InxPhyGpuSceneRuntime::ResidentFixedTickLimit(uint32_t requested, float fixedDuration) const noexcept
{
    if (requested == 1 || !m_fixedGpuNanoseconds)
        return 1;
    constexpr auto gpu = FrameWorkResource::Gpu;
    auto window = m_work.ResourceRemaining(gpu);
    // The first required fixed packet may use the indivisible GPU grant.
    // Bound that packet by one fixed interval, even if the background quota
    // is smaller than a single measured tick. Submit still accounts for it.
    if (window != 0 && (m_work.ResourceState(gpu).admitted == 0 || m_work.IsRequiredService())) {
        const auto interval = static_cast<uint64_t>(static_cast<double>(fixedDuration) * 1'000'000'000.0);
        window = (std::max)(window, interval);
    }
    return static_cast<uint32_t>(std::clamp<uint64_t>(window / m_fixedGpuNanoseconds, 1, requested));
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
    if (!m_enrolledWorlds[row] || m_enabledWorlds[row] == 0u)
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
                                       const std::vector<InxPhyGpuSceneParticipants> &participants, uint32_t fixedTicks)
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
    operation.projectStages.reserve(deviceImpulses.size());
    for (const auto &batch : deviceImpulses) {
        if (batch.bodyIds.empty())
            continue;
        const auto world = m_layout->WorldRow(batch.worldId);
        auto input = batch.input;
        if (input.buffer)
            input.buffer = input.buffer->Freeze();
        InxPhyGpuDeviceBodyExchange rows{
            world, worlds[world].ResolveExchangeBodies(batch.bodyIds), {}, std::move(input)};
        operation.projectStages.push_back({batch.substep, PhysicsParticipantStage::Exchange, {}, {}, std::move(rows)});
    }
    EncodeFixedParticipants(operation, participants);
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
            if (!prefix.stages && prefix.controls.empty())
                continue;
            const auto bodies = m_layout->worlds[world].ResolveExchangeBodies(prefix.rigidBodyIds);
            for (uint32_t substep = 0; substep < substeps; ++substep) {
                // Project exchange is the outer coupling pass; the native contact solver owns its iterations.
                const PhysicsParticipantStageInputs timing{
                    {fixed / static_cast<float>(substeps), fixed}, substep, substeps, 0, 1};
                for (const auto phase : phases) {
                    const bool controls = phase == Stage::Predict && substep == 0 && !prefix.controls.empty();
                    if (!(prefix.stages & PhysicsParticipantStageBit(phase)) && !controls)
                        continue;
                    const auto slot = substep * static_cast<uint32_t>(phases.size()) + static_cast<uint32_t>(phase);
                    InxPhyGpuFixedStageWork stage{substep, phase};
                    std::optional<PhysicsParticipant::PreparedStage> prepared;
                    if (phase == Stage::Exchange && !bodies.empty()) {
                        auto exchange = owner->PrepareDeviceRigidExchange(timing, prefix, slot);
                        if (exchange) {
                            stage.bodies =
                                InxPhyGpuDeviceBodyExchange{world, bodies, {exchange->motion}, {exchange->impulses}};
                            prepared = std::move(exchange->work);
                        }
                    } else {
                        prepared = owner->PrepareGpuStage(phase, timing, prefix, slot);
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
                                       PublicationConsumer consumer)
{
    if (commands.empty() && jointUpdates.empty() && !consumer)
        throw std::invalid_argument("inxphygpu scene edit requires commands or a publication consumer");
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
        if (!body)
            throw std::invalid_argument("inxphygpu scene edit requires an accepted body in the selected world");
        const std::pair key{world, *body};
        if (const auto *target = std::get_if<PhysicsBodyCommand::KinematicMove>(&command.operation)) {
            if (!target->position && !target->rotation)
                continue;
            if (!m_layout->CanDrive(*body, target->temporaryStatic) || !std::isfinite(target->duration) ||
                target->duration <= 0.0f || !std::isfinite(target->maxSpeed) || target->maxSpeed < 0.0f)
                throw std::invalid_argument(
                    "Physics movement requires a matching body, positive duration and speed limit");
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
    for (const auto &[first, last] : m_layout->colliderGeometry[*row])
        for (uint32_t leaf = first; leaf < last; ++leaf)
            if (triggers || (m_layout->geometries[leaf].flags & 2u) == 0)
                result.m_leaves.push_back(leaf);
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

InxPhyGpuSceneRuntime::PublicationWork InxPhyGpuSceneRuntime::PrepareParticleCollision(
    const InxPhyGpuFixedPublication &publication, uint32_t world, const Scene *scene,
    const std::shared_ptr<const particle::GpuParticleCollisionDevicePayload> &previous, uint64_t revision,
    ParticleConsumer publish)
{
    if (publication.m_layout != m_layout)
        throw std::invalid_argument("inxphygpu particle source does not match the scene publication");
    const auto &bodies = m_layout->worlds.at(world).bodies;
    std::vector<InxPhyGpuParticleSurface> surfaces;
    surfaces.reserve(m_layout->geometries.size());
    for (uint32_t row = 0; row < m_layout->geometries.size(); ++row) {
        const auto &geometry = m_layout->geometries[row];
        const auto &body = bodies[geometry.body];
        if (geometry.surface >= body.surfaces.size())
            continue;
        const auto &surface = body.surfaces[geometry.surface];
        surfaces.push_back(
            {{surface.colliderId, surface.generation, geometry.subshape, 0,
              static_cast<uintptr_t>(body.shapeRevision + 1)},
             {{row, NoModelIndex, static_cast<uint32_t>(surface.generation),
               static_cast<uint32_t>(surface.generation >> 32u)},
              {static_cast<uint32_t>(surface.colliderId), static_cast<uint32_t>(surface.colliderId >> 32u),
               static_cast<uint32_t>(surface.gameObjectId), static_cast<uint32_t>(surface.gameObjectId >> 32u)},
              {geometry.layers, (geometry.flags >> 1u) & 1u, 0u, 0u},
              geometry.halfBounds,
              geometry.boundsCenter,
              geometry.material},
             surface.target,
             (geometry.flags & 1u) != 0u});
    }
    if (!m_particles)
        m_particles = std::make_unique<InxPhyGpuParticleExport>(m_host, m_target);
    const InxPhyGpuParticleExport::Source source{m_step->PublishedParticleGeometry(), publication.PoseSource(world),
                                                 surfaces, publication.worlds.at(world).identity, m_layout};
    auto work = std::make_shared<InxPhyGpuParticleExport::Work>(
        m_particles->Prepare(m_host, source, scene, previous, revision));
    return {work->packet, {}, [this, work, publish = std::move(publish)](const auto &) mutable -> PublicationWork {
                auto packet = work->PrepareGrid(m_host);
                return {std::move(packet), [work, publish = std::move(publish)] { publish(work->Finish()); }};
            }};
}

FrameWorkFacts InxPhyGpuSceneRuntime::Describe() const
{
    FrameWorkFacts facts;
    facts.pending = m_operation || m_packet || m_receipt;
    facts.observe = m_receipt.has_value();
    if (m_receipt) {
        facts.gpuBusy = !m_receipt->ready;
        facts.host = {m_generation, 0, m_receipt->ready, false};
    } else if (m_packet && (m_preservation || !(m_packet->RequiresPreparation() || m_packet->HasPreservationWork()))) {
        facts.gpu = {m_generation, 0, true, static_cast<bool>(m_operation)};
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
        const auto bytes = std::max(uint64_t{4}, m_work.ResourceRemaining(FrameWorkResource::Transfer));
        auto prepared = m_packet->PreparePreservation(bytes, true, true);
        if (!prepared.ready)
            return false;
        m_preservation = std::move(prepared.copy);
    } else if (m_operation->integrate) {
        if (m_quiescentStreak >= 2 && m_step->SupportsQuiescentFixedSkip() && !m_poseTargets && !m_kinematicTargets &&
            m_pendingWrenchRows.empty() && !m_operation->host && !m_operation->captureContacts &&
            m_operation->commands.empty() && m_operation->jointUpdates.empty() && m_operation->fixedInputs.empty() &&
            m_operation->projectStages.empty() && m_operation->enabledWorldUpdate.empty() &&
            !m_operation->prepareFixedOutput) {
            m_quiescentClockCatchup = true;
            auto result = CapturePublication(m_step->BodyStates()->GetLastWriteSubmission());
            result.m_integrated = true;
            FinishAcceptedFixed(std::move(result), nullptr, nullptr, true);
            ++m_generation;
            return true;
        }
        const auto output = m_operation->host ? InxPhyGpuBodyPublication::Cpu : InxPhyGpuBodyPublication::Status;
        FixedOutput outputWork;
        if (auto prepare = std::exchange(m_operation->prepareFixedOutput, {}))
            outputWork = prepare(MakeRenderPoseRows(m_step->BodyStates(), m_layout, m_bodyCount));
        if (m_quiescentClockCatchup) {
            AppendQuiescentClockSync(outputWork.uploads);
            m_quiescentStreak = 0;
        }
        if (!m_operation->commands.empty() || !m_operation->jointUpdates.empty() || !m_operation->projectStages.empty())
            m_quiescentStreak = 0;
        m_operation->fixedOutputReadCount = outputWork.reads.size();
        m_operation->fixedMotion = std::move(outputWork.motion);
        const bool packedStatus = m_operation->fixedMotion && m_operation->fixedMotion->motion.PacksFixedStatus();
        m_packet = m_step->PrepareControlled(
            std::move(m_operation->commands), output, std::move(outputWork.uploads), m_operation->captureContacts,
            std::move(m_operation->jointUpdates), m_operation->fixedInputs, std::move(m_operation->projectStages),
            std::move(outputWork.dispatches), m_operation->fixedTicks, std::move(outputWork.reads),
            m_operation->enabledWorldUpdate, m_operation->activeWorlds, packedStatus);
        m_operation->sealFixedOutput = std::move(outputWork.seal);
        m_packetKind = Packet::Fixed;
    } else if (m_operation->commands.empty() && m_operation->jointUpdates.empty()) {
        auto result = CapturePublication(m_step->BodyStates()->GetLastWriteSubmission());
        result.worlds = m_acceptedWorlds;
        PrepareConsumer(std::move(result));
    } else {
        std::vector<rhi::ComputeBufferUpdate> clockUpdates;
        if (m_quiescentClockCatchup)
            AppendQuiescentClockSync(clockUpdates);
        m_quiescentStreak = 0;
        m_packet = m_step->PrepareEdits(std::move(m_operation->commands), std::move(m_operation->jointUpdates),
                                        std::move(clockUpdates));
        m_packetKind = Packet::Edit;
    }
    ++m_generation;
    return true;
}

void InxPhyGpuSceneRuntime::AppendQuiescentClockSync(std::vector<rhi::ComputeBufferUpdate> &updates)
{
    m_quiescentClockCatchup = false;
    std::vector<InxPhyGpuStateHandoff::WorldClockSeed> seeds;
    seeds.reserve(m_acceptedWorlds.size());
    for (uint32_t world = 0; world < m_acceptedWorlds.size(); ++world) {
        auto &accepted = m_acceptedWorlds[world];
        if (!accepted.quiescentHeader)
            continue;
        accepted.quiescentHeader = false;
        seeds.push_back({world, accepted.clockSeconds, static_cast<uint32_t>(accepted.identity.fixedStepIndex)});
    }
    m_step->AppendWorldClockSync(updates, seeds);
}

bool InxPhyGpuSceneRuntime::Submit()
{
    const auto &packet = m_preservation ? m_preservation : m_packet;
    const auto kind = m_preservation ? Packet::Preserve : m_packetKind;
    const auto bytes = packet->GetTransferBytes();
    const auto prediction = kind == Packet::Fixed && m_fixedGpuNanoseconds != 0
                                ? m_fixedGpuNanoseconds * m_operation->fixedTicks
                                : 4'000 * std::max(uint64_t{1}, packet->GetDispatchCount());
    if (!m_work.CanAdmitResource(FrameWorkResource::Gpu, prediction, true) ||
        (bytes != 0 && !m_work.CanAdmitResource(FrameWorkResource::Transfer, bytes, true)) || !packet->TrySubmit())
        return false;
    m_receipt.emplace(Receipt{packet->GetCompletion(), kind, m_work.Opportunity(),
                              m_work.RecordAcceptedResource(FrameWorkResource::Gpu, prediction),
                              bytes == 0 ? 0 : m_work.RecordAcceptedResource(FrameWorkResource::Transfer, bytes),
                              bytes});
    if (kind == Packet::Fixed) {
        if (m_fixedGpuNanoseconds == 0)
            m_fixedGpuNanoseconds = prediction / m_operation->fixedTicks;
        for (const auto &accept : m_operation->acceptProjectStages)
            accept();
        m_operation->acceptProjectStages.clear();
    }
    ++m_generation;
    return true;
}

void InxPhyGpuSceneRuntime::Observe()
{
    if (m_receipt && !m_receipt->ready && m_receipt->completion.IsComplete()) {
        m_receipt->ready = true;
        ++m_generation;
        m_work.ReportProgress();
    }
}

void InxPhyGpuSceneRuntime::Finish()
{
    const auto kind = m_receipt->kind;
    if (const auto measured = m_receipt->completion.GetDeviceElapsedNanoseconds()) {
        const auto nanos = static_cast<uint64_t>(*measured);
        m_work.ObserveResource(FrameWorkResource::Gpu, nanos, m_receipt->opportunity, m_receipt->gpuGrant);
        if (kind == Packet::Fixed)
            m_fixedGpuNanoseconds = std::max(uint64_t{1}, nanos / m_operation->fixedTicks);
    }
    if (m_receipt->transferBytes != 0)
        m_work.ObserveResource(FrameWorkResource::Transfer, m_receipt->transferBytes, m_receipt->opportunity,
                               m_receipt->transferGrant);
    m_receipt.reset();
    if (kind == Packet::Preserve) {
        m_preservation.reset();
        return;
    }
    const auto packet = std::exchange(m_packet, {});
    if (m_retiring)
        return;
    if (kind == Packet::Initialize) {
        for (const auto &targets : m_reboundTargets)
            for (size_t channel = 0; channel < targets.size(); ++channel)
                CompleteAuthoredTarget(targets[channel], static_cast<uint8_t>(1u << channel));
        m_reboundTargets.clear();
        if (!m_operation) {
            auto result = CapturePublication(packet->GetSubmission());
            result.worlds = m_acceptedWorlds;
            result.m_kinematicTargets = m_kinematicTargets;
            RetainWrenches(result, m_pendingWrenchRows);
            m_initialPublication.emplace(std::move(result));
        }
    } else if (kind == Packet::Fixed) {
        FinishFixed(packet);
    } else if (kind == Packet::FixedStatusDetails) {
        FinishFixedStatusDetails(*packet);
    } else if (kind == Packet::Edit) {
        auto result = CapturePublication(packet->GetSubmission());
        result.worlds = m_acceptedWorlds;
        PrepareConsumer(std::move(result));
    } else if (kind == Packet::Reports) {
        FinishReports(*packet);
    } else {
        if (auto seal = std::exchange(m_sealConsumer, {}))
            seal();
        auto next = std::exchange(m_continueConsumer, {});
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
        const auto readback = packet->Readback(m_operation->fixedOutputReadCount);
        (void)readback->IsComplete();
        const auto data = readback->GetData();
        result.hostBodies.resize(uint64_t{m_bodyCount} * m_layout->worlds.size());
        const auto bytes = result.hostBodies.size() * sizeof(InxPhyGpuBodyState);
        std::memcpy(result.hostBodies.data(), data.data(), bytes);
        FinishAcceptedFixed(std::move(result), data.data() + bytes, packet.get());
        return;
    }
    std::array<uint32_t, 2> summary{0u, 1u};
    const auto &motion = m_operation->fixedMotion;
    if (motion && motion->motion.PacksFixedStatus()) {
        auto &words = m_operation->fixedMotionWords;
        words.swap(motion->readbackScratch);
        motion->motion.ReadWords(packet.get(), words);
        std::memcpy(&summary[0], &words.back()[0], sizeof(uint32_t));
        std::memcpy(&summary[1], &words.back()[1], sizeof(uint32_t));
    } else {
        const auto readback = packet->Readback(m_operation->fixedOutputReadCount);
        (void)readback->IsComplete();
        readback->ReadInto(summary.data(), sizeof(summary));
    }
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
    m_failedFixedPacket = packet;
    m_pendingPublication.emplace(std::move(result));
    m_packet = m_step->PrepareFixedStatusDetails();
    m_packetKind = Packet::FixedStatusDetails;
}

void InxPhyGpuSceneRuntime::FinishFixedStatusDetails(const rhi::PreparedComputeBatch &packet)
{
    auto readback = packet.Readback(0);
    (void)readback->IsComplete();
    const auto details = readback->GetData();
    auto result = std::exchange(m_pendingPublication, std::nullopt);
    const auto fixed = std::exchange(m_failedFixedPacket, {});
    FinishAcceptedFixed(std::move(*result), details.data(), fixed.get());
}

void InxPhyGpuSceneRuntime::FinishAcceptedFixed(InxPhyGpuFixedPublication result, const uint8_t *headers,
                                                const rhi::PreparedComputeBatch *packet, bool quiescentHeader)
{
    const auto worldCount = m_layout->worlds.size();
    const auto &enabled = FixedEnabledWorlds();
    for (size_t world = 0; world < worldCount; ++world) {
        if (!enabled[world]) {
            result.m_unadvancedWorlds = true;
            const auto &prior = m_acceptedWorlds[world];
            result.worlds.push_back({prior.identity, 0, prior.identity.fixedStepIndex, false, 0, prior.clockSeconds,
                                     prior.quiescentHeader});
            continue;
        }
        const auto &identity = m_operation->identities[world];
        uint32_t status = 0;
        uint32_t ticks = m_operation->fixedTicks;
        if (headers) {
            ModelWords header;
            std::memcpy(&header, headers + world * sizeof(header), sizeof(header));
            status = header[1];
            if (status != 0)
                ticks = header[3];
        }
        // On rejection the device carries the state and ordinal of the last accepted tick.
        auto accepted = ticks != 0 ? identity : m_acceptedWorlds[world].identity;
        if (ticks != 0)
            accepted.fixedStepIndex -= m_operation->fixedTicks - ticks;
        float stepDuration = m_activeFixedInputs[world].duration;
        for (const auto &input : m_operation->fixedInputs) {
            if (input.world == world && input.durationChanged) {
                stepDuration = input.value.duration;
                break;
            }
        }
        const float clockSeconds = m_acceptedWorlds[world].clockSeconds + stepDuration * static_cast<float>(ticks);
        const bool keepQuiescent = quiescentHeader || (ticks == 0 && m_acceptedWorlds[world].quiescentHeader);
        result.worlds.push_back({accepted, status, identity.fixedStepIndex, false, ticks, clockSeconds, keepQuiescent});
    }
    for (const auto world : m_operation->projectWorlds) {
        auto &resultWorld = result.worlds[world];
        if (resultWorld.status != 0) {
            resultWorld.projectStateInvalidated = true;
            m_projectStepFailed = true;
        }
    }
    if (auto seal = std::exchange(m_operation->sealFixedOutput, {});
        seal &&
        std::any_of(result.worlds.begin(), result.worlds.end(), [](const auto &world) { return world.status == 0; }))
        seal();
    const auto &motion = m_operation->fixedMotion;
    if (motion && packet) {
        auto &words = m_operation->fixedMotionWords;
        if (words.empty()) {
            words.swap(motion->readbackScratch);
            motion->motion.ReadWords(packet, words);
        }
        result.observedFields = motion->fields;
        result.m_observedMotion = motion->motion.Decode(words);
        words.swap(motion->readbackScratch);
        result.m_observedMotionRanges.resize(result.worlds.size());
        for (const auto &range : motion->ranges)
            if (result.worlds[range.world].status == 0)
                result.m_observedMotionRanges[range.world] = {range.first, range.count};
    }
    if (m_operation->captureContacts) {
        result.contacts.resize(worldCount * result.substeps);
        if (m_step->HasContactReports() && packet) {
            const bool packedStatus = motion && motion->motion.PacksFixedStatus();
            const auto statusReads = m_operation->host || (m_step->FixedStatus() && !packedStatus) ? 1u : 0u;
            auto receipt = packet->Readback(m_operation->fixedOutputReadCount + statusReads);
            (void)receipt->IsComplete();
            const auto counts = receipt->GetData();
            std::vector<uint32_t> acceptedCounts(result.contacts.size());
            for (size_t row = 0; row < acceptedCounts.size(); ++row)
                if (result.worlds[row % worldCount].status == 0)
                    std::memcpy(&acceptedCounts[row], counts.data() + row * sizeof(uint32_t), sizeof(uint32_t));
            if (auto next = m_step->PrepareContactReports(acceptedCounts)) {
                for (size_t row = 0; row < acceptedCounts.size(); ++row)
                    result.contacts[row].resize(acceptedCounts[row]);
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
    auto result = std::exchange(m_pendingPublication, std::nullopt);
    auto readback = packet.Readback(0);
    (void)readback->IsComplete();
    const auto data = readback->GetData();
    size_t offset = 0;
    for (auto &reports : result->contacts) {
        if (reports.empty())
            continue;
        const auto bytes = reports.size() * sizeof(InxPhyGpuContactReport);
        std::memcpy(reports.data(), data.data() + offset, bytes);
        offset += bytes;
    }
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
        for (size_t i = 0; i < publication.worlds.size(); ++i)
            if (enabled[i] && publication.worlds[i].status == 0)
                m_acceptedWorlds[i] = publication.worlds[i];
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
    return m_host.Queue().WaitFor(m_receipt->completion.GetSubmission(), nanoseconds) ? FrameWorkWaitResult::Progress
                                                                                      : FrameWorkWaitResult::Waiting;
}

FrameWorkWaitResult InxPhyGpuSceneRuntime::WaitForProgress(uint64_t nanoseconds)
{
    if (m_receipt)
        return WaitForSubmittedReceipt(nanoseconds);
    if (m_packet && m_packet->RequiresPreparation())
        if (const auto moved = m_packet->WaitForPreparation(nanoseconds))
            return *moved ? FrameWorkWaitResult::Progress : FrameWorkWaitResult::Waiting;
    const auto ticket = m_host.Queue().GetCapacityPredecessor();
    if (ticket.IsValid())
        return m_host.Queue().WaitFor(ticket, nanoseconds) ? FrameWorkWaitResult::Progress
                                                           : FrameWorkWaitResult::Waiting;
    return FrameWorkWaitResult::Blocked;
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
    ++m_generation;
}

bool InxPhyGpuSceneRuntime::CanRetire() const noexcept
{
    return !m_packet && !m_preservation && !m_receipt;
}

} // namespace infernux::physics::inxphygpu
