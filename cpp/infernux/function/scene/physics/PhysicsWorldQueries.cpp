// SPDX-FileCopyrightText: 2026 Infernux contributors
// SPDX-License-Identifier: Apache-2.0
//
// Batched Rigidbody state gathering/device export, raycasts, shape casts, volume overlaps,
// collider penetration queries, and GPU particle collision scene preparation.

#include "PhysicsWorldInternal.h"

namespace infernux
{

void PhysicsWorld::PrepareInxPhyGpuQueries(const std::vector<PhysicsDomain *> &domains, bool poseOnly) const
{
    RequireOwnerThread();
    auto &physics = *const_cast<PhysicsWorld *>(this);
    std::vector<PhysicsDomain *> editable;
    for (auto *domain : domains) {
        RequireHealthyStep(*domain);
        if (domain->retainingSceneTopology)
            throw std::logic_error("GPU physics query requires the retained scene replacement to finish");
        if (IsFixedPublicationHeld(*domain))
            continue;
        physics.CompleteDomainStep(*domain);
        if (IsFixedPublicationHeld(*domain))
            continue;
        FlushAuthoring(*domain);
        editable.push_back(domain);
    }
    if (editable.empty())
        return;
    const auto count = EngineConfig::Get().physicsCollisionSteps;
    if (count <= 0)
        throw std::invalid_argument("Physics substeps must be positive");
    const auto substeps = static_cast<uint32_t>(count);
    std::vector<PhysicsDomain *> topologies;
    for (auto *domain : editable) {
        if (!physics.AdvanceInxPhyGpuEdit(*domain, true) || !physics.EnsureStaticBoundaries(*domain) ||
            !physics.PollInxPhyGpuTopology(*domain, true))
            throw std::runtime_error("Synchronous physics read is waiting for authored scene geometry");
        if (NeedsInxPhyGpuTopology(*domain, substeps)) {
            if (!physics.StageInxPhyGpuSetup(*domain))
                throw std::runtime_error("Synchronous physics read is waiting for authored scene geometry");
            topologies.push_back(domain);
        }
    }
    // Seal all compatible replacements at this boundary so their device
    // handoffs and subsequent edits keep one arena per model.
    physics.LaunchInxPhyGpuTopologies(topologies, substeps);
    std::exception_ptr topologyFailure;
    for (auto *domain : topologies) {
        try {
            if (!physics.PollInxPhyGpuTopology(*domain, true))
                throw std::runtime_error("Synchronous physics read could not publish the staged scene geometry");
        } catch (...) {
            // The query admitted these members together. Settle them all before
            // reporting the first error so no sibling retains a rejected batch.
            if (!topologyFailure)
                topologyFailure = std::current_exception();
        }
    }
    if (topologyFailure)
        std::rethrow_exception(topologyFailure);
    std::vector<PhysicsGpuSceneEdit> pending;
    for (auto *domain : editable) {
        if (poseOnly && domain->nativeFixedPublication && !domain->HasGpuJointEdits() && CanDeferFixedForces(*domain))
            continue;
        physics.CollectInxPhyGpuEdit(*domain, pending);
    }
    physics.DispatchInxPhyGpuEdits(std::move(pending));
    for (auto *domain : domains)
        if (!physics.AdvanceInxPhyGpuEdit(*domain, true))
            throw std::runtime_error("Synchronous physics read could not publish the admitted GPU edits");
}

const physics::inxphygpu::InxPhyGpuFixedPublication &
PhysicsWorld::InxPhyGpuQueryPublication(const PhysicsDomain &domain) const
{
    const auto &publication = *domain.nativeFixedPublication;
    const auto &identity = publication.WorldState(domain.owner.id).identity;
    if (identity.simulationEpoch != domain.owner.simulation.simulationEpoch ||
        (IsFixedPublicationHeld(domain) && identity.fixedStepIndex != domain.stepIndex))
        throw std::logic_error("inxphygpu query has no matching scene publication");
    return publication;
}

std::vector<Collider *> PhysicsWorld::QueryColliders(PhysicsDomain &domain, const PhysicsQueryShape &shape,
                                                     uint32_t layers, bool triggers) const
{
    const auto request = QueryVolume(shape, layers, triggers);
    std::vector<Collider *> colliders;
    if (domain.UsesGpu()) {
        const auto &publication = ReadInxPhyGpuQueryPublication(domain);
        const auto query =
            domain.nativeRuntime->PrepareOverlap(publication, publication.WorldRow(domain.owner.id), request);
        if (!query.packet)
            return {};
        RunPreparedWork(domain, query.packet);
        FrameWorkOwner::Scope materialize(*m_gpuWork);
        colliders = query.ReadOverlaps();
    } else {
        SealSpatialQuery(domain);
        if (domain.cpuScene)
            return JoltCpuQueries(*domain.cpuScene).Overlap(shape, {layers, triggers});
        return {};
    }
    std::sort(colliders.begin(), colliders.end(),
              [](const auto *a, const auto *b) { return a->GetComponentID() < b->GetComponentID(); });
    colliders.erase(std::unique(colliders.begin(), colliders.end()), colliders.end());
    return colliders;
}

bool PhysicsWorld::QueryClosestCast(PhysicsDomain &domain, const PhysicsQueryShape &shape, const glm::vec3 &direction,
                                    float maximum, RaycastHit &hit, uint32_t layers, bool triggers) const
{
    const auto volume = QueryVolume(shape, layers, triggers);
    ValidateRayInput({volume.pose.position[0], volume.pose.position[1], volume.pose.position[2]}, direction, maximum);
    if (!domain.UsesGpu()) {
        SealSpatialQuery(domain);
        hit = {};
        return domain.cpuScene &&
               JoltCpuQueries(*domain.cpuScene).Cast(shape, direction, maximum, hit, {layers, triggers});
    }
    return RunGpuShapeCast(domain, volume, direction, maximum, hit);
}

bool PhysicsWorld::RunGpuShapeCast(PhysicsDomain &domain, const physics::inxphygpu::InxPhyGpuQueryVolume &volume,
                                   const glm::vec3 &direction, float maximum, RaycastHit &hit,
                                   const BoxCollider *swept) const
{
    using namespace physics::inxphygpu;
    hit = {};
    if (!volume.layers)
        return false;
    const glm::dvec3 delta(direction);
    const auto unit = glm::vec3(delta / std::hypot(delta.x, delta.y, delta.z));
    const ModelVector motion{unit.x, unit.y, unit.z, swept ? 1.0e-3f : 0.0f};
    const auto &publication = ReadInxPhyGpuQueryPublication(domain);
    InxPhyGpuSceneVolumeRead query;
    if (swept) {
        const InxPhyGpuSceneSweepSource source{ColliderBodyIdentity(*swept), swept->GetComponentID(),
                                               swept->GetLifetimeGeneration(), swept->GetGameObject()->GetID()};
        query = domain.nativeRuntime->PrepareShapeCast(publication, publication.WorldRow(domain.owner.id), volume,
                                                       motion, maximum, &source, *CaptureColliderPairs(domain));
    } else {
        query = domain.nativeRuntime->PrepareShapeCast(publication, publication.WorldRow(domain.owner.id), volume,
                                                       motion, maximum, nullptr, {});
    }
    if (!query.packet)
        return false;
    RunPreparedWork(domain, query.packet);
    FrameWorkOwner::Scope materialize(*m_gpuWork);
    hit = query.ReadCast();
    return hit.bodyId != UINT32_MAX;
}

namespace
{
bool HasPendingCpuAuthoring(const PhysicsDomain &domain)
{
    const auto &world = domain.owner;
    const auto &store = *world.stores.physics;
    const auto &transforms = *world.stores.transforms;
    return store.HasDirtyColliders(world) || store.HasPendingBodyCreations(world) ||
           store.HasPendingBroadphaseAdds(world) || store.HasPendingBroadphaseRemoves(world) ||
           store.HasPendingJointDependencies(world) || transforms.HasPendingAuthoredPoseWrites() ||
           (!domain.bodyIds.empty() && PhysicMaterial::GetSurfaceRevision() != domain.surfaceRevision);
}

bool HasBlockingGpuCommandForBody(const PhysicsDomain &domain, uint32_t bodyId, bool poseOnly)
{
    for (const auto &entry : domain.gpuBodyCommands) {
        if (entry.command.bodyId != bodyId)
            continue;
        if (!poseOnly)
            return true;
        if (!std::holds_alternative<PhysicsBodyCommand::Force>(entry.command.operation) &&
            !std::holds_alternative<PhysicsBodyCommand::GravityFactor>(entry.command.operation))
            return true;
    }
    return false;
}

// During a script read another body may be entering or leaving the world, or
// unrelated joints/forces may be staged. A topology/edit already in flight or
// a device-resident impulse batch still requires the normal barrier.
bool CanReadPublishedGpuDomainWithoutBarrier(const PhysicsDomain &domain)
{
    if (!domain.UsesGpu() || !domain.nativeFixedPublication)
        return false;
    const auto &sim = domain.owner.simulation;
    const auto &identity = domain.nativeFixedPublication->WorldState(domain.owner.id).identity;
    return identity.simulationEpoch == sim.simulationEpoch && !domain.nativeNeedsLayout &&
           domain.nativeLayoutEpoch == sim.simulationEpoch && !(domain.stepPending && !domain.stepCompleted) &&
           !domain.retainingSceneTopology && !domain.nativeTopology && !domain.nativeTopologyQueued &&
           !domain.nativeEdit && !domain.pendingRagdollHead && domain.gpuImpulseBatches.empty() &&
           !HasPendingCpuAuthoring(domain);
}

bool MatchesPublishedGpuBody(const PhysicsDomain &domain, uint32_t bodyId)
{
    const auto it = domain.bodyActors.find(bodyId);
    if (it == domain.bodyActors.end() || !it->second.HasGpuBody())
        return false;
    const auto &store = *domain.owner.stores.physics;
    const auto &actor = store.GetActor(it->second.actor);
    if (!actor.bodyInBroadphase || actor.sceneSuspended || !actor.rigidbody || !actor.rigidbody->IsEnabled() ||
        actor.rigidbody->IsArticulationBody() || it->second.rigidbody != actor.rigidbody->GetECSHandle())
        return false;
    const auto &publication = *domain.nativeFixedPublication;
    return publication.HasUneditedBody(publication.WorldRow(domain.owner.id), it->second.actor, bodyId,
                                       it->second.stagedShapeRevision);
}

bool CanKeepObservedRows(const PhysicsDomain &domain, const PhysicsFixedMotionRows &rows, bool poseOnly)
{
    if (!CanReadPublishedGpuDomainWithoutBarrier(domain))
        return false;
    // The selection stores sorted, unique body identities, independent of
    // the requested output order and of the device's current slot numbers.
    return std::none_of(domain.gpuBodyCommands.begin(), domain.gpuBodyCommands.end(), [&](const auto &entry) {
        if (!std::binary_search(rows.bodies.begin(), rows.bodies.end(), entry.command.bodyId))
            return false;
        if (!poseOnly)
            return true;
        return !std::holds_alternative<PhysicsBodyCommand::Force>(entry.command.operation) &&
               !std::holds_alternative<PhysicsBodyCommand::GravityFactor>(entry.command.operation);
    });
}

bool MatchesObservedBody(const PhysicsDomain &domain, const PhysicsBodyMotionState &row)
{
    const auto it = domain.bodyActors.find(row.bodyId);
    if (it == domain.bodyActors.end() || it->second.stagedShapeRevision != row.shapeRevision)
        return false;
    return MatchesPublishedGpuBody(domain, row.bodyId);
}

PhysicsStateFields MotionFieldsForBoxes(PhysicsStateFields fields)
{
    return static_cast<PhysicsStateFields>(static_cast<uint32_t>(fields) |
                                           static_cast<uint32_t>(PhysicsStateFields::CenterOfMass) |
                                           static_cast<uint32_t>(PhysicsStateFields::Rotation));
}

} // namespace

void PhysicsWorld::MaterializeStateBatch(PhysicsDomain &domain, PhysicsRigidbodyStateBatch &batch,
                                         const PhysicsGpuBoxExport &boxes, PhysicsStateFields fields,
                                         bool storeCache) const
{
    batch.boxes.reserve(boxes.boxes.size());
    for (const auto &binding : boxes.boxes) {
        const auto &body = batch.states[binding.bodyIndex];
        const auto &box = binding.author;
        batch.boxes.push_back(
            {binding.bodyIndex,
             {box.memberIndex, body.centerOfMass + body.rotation * box.centerOfMassOffset,
              glm::normalize(body.rotation * box.localRotation), box.halfExtents, box.friction, box.bounciness}});
    }
    const auto generation = batch.sources.front().numericalGeneration;
    const bool cache = storeCache && HasPhysicsStateField(fields, PhysicsStateFields::All);
    for (auto &state : batch.states) {
        if (!HasPhysicsStateField(fields, PhysicsStateFields::Rotation))
            state.rotation = glm::quat(1.0f, 0.0f, 0.0f, 0.0f);
        if (!HasPhysicsStateField(fields, PhysicsStateFields::CenterOfMass))
            state.centerOfMass = glm::vec3(0.0f);
        if (cache)
            domain.requestedMotion[state.bodyId] = {generation, state, fields};
    }
}

PhysicsRigidbodyStateSelection PhysicsWorld::SelectRigidbodyStates(const std::vector<Rigidbody *> &bodies,
                                                                   PhysicsStateFields fields) const
{
    RequireOwnerThread();
    PhysicsRigidbodyStateSelection selection;
    selection.fields = fields;
    selection.order.reserve(bodies.size());
    std::unordered_map<uint64_t, size_t> byWorld;
    std::vector<std::vector<uint32_t>> byGroup;
    for (auto *body : bodies) {
        if (!body || !body->IsEnabled() || body->IsDestroyed() || !body->GetGameObject())
            throw std::invalid_argument("Physics batch requires live enabled Rigidbody components");
        const auto id = body->GetBodyId();
        const auto *registration = FindBodyRegistration(id);
        if (!registration || registration->backend == Backend::StaticBoundary)
            throw std::invalid_argument("Physics batch requires registered Rigidbody identities");
        auto &domain = DomainForComponent(*body);
        const auto [entry, inserted] = byWorld.try_emplace(domain.owner.id, selection.worlds.size());
        if (inserted) {
            selection.worlds.push_back({domain.owner.id,
                                        domain.owner.simulation.simulationEpoch,
                                        domain.bodyIdentityRevision,
                                        registration->backend == Backend::Gpu,
                                        {}});
            byGroup.emplace_back();
        }
        byGroup[entry->second].push_back(id);
        selection.order.emplace_back(entry->second, id);
    }
    for (size_t group = 0; group < byGroup.size(); ++group) {
        auto &ids = byGroup[group];
        std::sort(ids.begin(), ids.end());
        ids.erase(std::unique(ids.begin(), ids.end()), ids.end());
        selection.worlds[group].rows =
            std::make_shared<PhysicsFixedMotionRows>(PhysicsFixedMotionRows{std::move(ids), fields});
    }
    for (auto &[group, index] : selection.order) {
        const auto &ids = selection.worlds[group].rows->bodies;
        index = static_cast<uint32_t>(std::lower_bound(ids.begin(), ids.end(), index) - ids.begin());
    }
    return selection;
}

PhysicsDomain &PhysicsWorld::ResolveStateSelectionWorld(const PhysicsRigidbodyStateSelection::World &group) const
{
    auto *world = SceneManager::Instance().FindRuntimeWorld(group.id);
    if (!world || !world->physics || world->physics->retiring ||
        world->simulation.simulationEpoch != group.simulationEpoch)
        throw std::invalid_argument("Rigidbody state selection belongs to a retired physics world");
    auto &domain = *world->physics;
    RequireHealthyStep(domain);
    if (group.bodyIdentityRevision != domain.bodyIdentityRevision) {
        for (const auto id : group.rows->bodies)
            if (domain.bodyIds.find(id) == domain.bodyIds.end())
                throw std::invalid_argument("Rigidbody state selection contains a retired body");
        group.bodyIdentityRevision = domain.bodyIdentityRevision;
    }
    return domain;
}

void PhysicsWorld::PrepareRigidbodyStates(const PhysicsRigidbodyStateSelection &selection)
{
    RequireOwnerThread();
    std::vector<PhysicsDomain *> domains;
    domains.reserve(selection.worlds.size());
    for (const auto &world : selection.worlds)
        domains.push_back(&ResolveStateSelectionWorld(world));
    if (!HasPhysicsStateField(selection.fields, PhysicsStateFields::All))
        return;
    for (size_t group = 0; group < domains.size(); ++group) {
        const auto &world = selection.worlds[group];
        if (!world.gpu)
            continue;
        auto &domain = *domains[group];
        auto &requests = domain.nextFixedMotion;
        if (domain.nextFixedMotionEpoch != world.simulationEpoch) {
            requests.clear();
            domain.nextFixedMotionEpoch = world.simulationEpoch;
        }
        if (requests.empty() || requests.back() != world.rows)
            requests.push_back(world.rows);
    }
}

std::optional<std::vector<const PhysicsBodyMotionState *>>
PhysicsWorld::ReadPreparedRigidbodyStates(const PhysicsRigidbodyStateSelection &selection) const
{
    RequireOwnerThread();
    const auto required = static_cast<uint32_t>(selection.fields) & static_cast<uint32_t>(PhysicsStateFields::All);
    struct ObservedGroup
    {
        GpuFixedPublication::MotionRange range;
        const PhysicsDomain *changedLayout;
    };
    std::vector<ObservedGroup> groups;
    groups.reserve(selection.worlds.size());
    for (const auto &group : selection.worlds) {
        auto &domain = ResolveStateSelectionWorld(group);
        if (group.gpu && !domain.presentationPoseReadDepth && !IsFixedPublicationHeld(domain) &&
            !(domain.stepPending && !domain.stepCompleted) && !domain.retainingSceneTopology &&
            HasPendingCpuAuthoring(domain)) {
            FlushAuthoring(domain);
        }
        // Scene-wide in-flight work requires the regular barrier. For unedited
        // published bodies, check the affected identities before touching the device.
        if (!group.gpu || (!IsFixedPublicationHeld(domain) && !CanReadPublishedGpuDomainWithoutBarrier(domain)))
            return std::nullopt;
        const bool poseOnly = ReadsOnlyPose(selection.fields);
        const bool edited = !IsFixedPublicationHeld(domain) &&
                            (domain.nativeBodyLayoutDirty || domain.gpuJointLayoutDirty || domain.HasGpuJointEdits() ||
                             (!domain.gpuBodyCommands.empty() && !(poseOnly && CanDeferFixedForces(domain))));
        if (edited && !CanKeepObservedRows(domain, *group.rows, poseOnly))
            return std::nullopt;
        const auto &publication = InxPhyGpuQueryPublication(domain);
        const auto observed = publication.ObservedMotion(group.id);
        if (!observed || (required & ~static_cast<uint32_t>(publication.observedFields)) != 0)
            return std::nullopt;
        groups.push_back({*observed, edited ? &domain : nullptr});
    }
    // Resolve every row before exposing any of them to the array writer.
    std::vector<const PhysicsBodyMotionState *> result;
    result.reserve(selection.order.size());
    for (const auto &[group, index] : selection.order) {
        const auto [begin, end] = groups[group].range;
        const auto id = selection.worlds[group].rows->bodies[index];
        auto state = index < static_cast<size_t>(end - begin) ? begin + index : end;
        if (state == end || state->bodyId != id) {
            // A shared publication may include other requests for the same world.
            state =
                std::lower_bound(begin, end, id, [](const auto &entry, auto bodyId) { return entry.bodyId < bodyId; });
            if (state == end || state->bodyId != id)
                return std::nullopt;
        }
        if (groups[group].changedLayout && !MatchesObservedBody(*groups[group].changedLayout, *state))
            return std::nullopt;
        result.push_back(state);
    }
    return result;
}

PhysicsRigidbodyStateBatch
PhysicsWorld::GatherRigidbodyStates(const std::vector<Rigidbody *> &bodies, PhysicsStateFields fields,
                                    bool includeBoxes, bool triggers,
                                    const std::vector<PhysicsDeviceQueryOutput> &exports) const
{
    return GatherRigidbodyStateRows(bodies, fields, includeBoxes, triggers, exports, false);
}

PhysicsRigidbodyStateBatch PhysicsWorld::GatherRigidbodyStateRows(const std::vector<Rigidbody *> &bodies,
                                                                  PhysicsStateFields fields, bool includeBoxes,
                                                                  bool triggers,
                                                                  const std::vector<PhysicsDeviceQueryOutput> &exports,
                                                                  bool sealed) const
{
    RequireOwnerThread();
    if (bodies.empty())
        return {};
    for (const auto &binding : exports)
        if (binding.field > PhysicsDeviceQueryField::ShapeBounciness ||
            (!includeBoxes && binding.field >= PhysicsDeviceQueryField::ShapeBodyIndex))
            throw std::invalid_argument("Physics export requires its requested state family");
    struct Group
    {
        PhysicsDomain *domain;
        Backend backend;
        std::vector<Rigidbody *> bodies;
        std::vector<JoltCpuQueries::BodyRequest> cpuRequests;
        std::vector<size_t> indices;
        PhysicsRigidbodyStateBatch batch;
        PhysicsGpuMotionExport motion;
        std::vector<size_t> missingMotionRows;
        PhysicsGpuBoxExport gpuBoxes;
    };
    std::vector<Group> groups;
    std::unordered_map<PhysicsDomain *, size_t> byOwner;
    std::vector<uint8_t> cpuRows;
    const bool exportMotion = std::any_of(exports.begin(), exports.end(), [](const auto &value) {
        return value.field <= PhysicsDeviceQueryField::MotionInverseInertia;
    });
    const auto cpuFields = exportMotion ? PhysicsStateFields::All : fields;
    for (size_t row = 0; row < bodies.size(); ++row) {
        auto *body = bodies[row];
        if (!body || !body->IsEnabled() || body->IsDestroyed() || !body->GetGameObject())
            throw std::invalid_argument("Physics batch requires live enabled Rigidbody components");
        const auto bodyId = body->GetBodyId();
        const auto *registration = FindBodyRegistration(bodyId);
        if (!registration || registration->backend == Backend::StaticBoundary)
            throw std::invalid_argument("Physics batch requires registered Rigidbody identities");
        auto &domain = DomainForComponent(*body);
        const auto [index, inserted] = byOwner.try_emplace(&domain, groups.size());
        if (inserted)
            groups.push_back(Group{&domain, registration->backend});
        auto &group = groups[index->second];
        if (group.backend == Backend::Cpu) {
            group.cpuRequests.push_back({bodyId, body});
            if (!exports.empty()) {
                if (cpuRows.empty())
                    cpuRows.resize(bodies.size());
                cpuRows[row] = 1;
            }
        } else {
            group.bodies.push_back(body);
        }
        group.indices.push_back(row);
    }
    const bool direct = groups.size() == 1 && (groups.front().backend == Backend::Gpu || exports.empty());
    const auto aggregateRows = direct ? size_t{0} : bodies.size();
    PhysicsRigidbodyStateBatch batch;
    if (!direct)
        batch.bodies = bodies;
    batch.states.resize(aggregateRows);
    batch.sourceForBody.resize(aggregateRows);
    std::vector<uint32_t> shapeCounts(aggregateRows, 0u);
    std::vector<std::vector<PhysicsRigidbodyBoxState>> boxes(aggregateRows);
    if (!sealed) {
        const bool poseOnly = !includeBoxes && exports.empty() && ReadsOnlyPose(fields);
        std::vector<PhysicsDomain *> gpuDomains;
        for (const auto &group : groups) {
            if (group.backend != Backend::Gpu)
                continue;
            auto &domain = *group.domain;
            if (!IsFixedPublicationHeld(domain)) {
                const_cast<PhysicsWorld *>(this)->CompleteDomainStep(domain);
                if (!IsFixedPublicationHeld(domain) && !domain.retainingSceneTopology && HasPendingCpuAuthoring(domain))
                    FlushAuthoring(domain);
            }
            const bool canUseCurrent =
                IsFixedPublicationHeld(domain) || !HasDomainControl(domain, poseOnly) ||
                (CanReadPublishedGpuDomainWithoutBarrier(domain) &&
                 std::all_of(group.bodies.begin(), group.bodies.end(), [&](const Rigidbody *body) {
                     const auto id = body->GetBodyId();
                     return !HasBlockingGpuCommandForBody(domain, id, poseOnly) && MatchesPublishedGpuBody(domain, id);
                 }));
            if (!canUseCurrent)
                gpuDomains.push_back(&domain);
        }
        if (!gpuDomains.empty())
            PrepareInxPhyGpuQueries(gpuDomains, poseOnly);
    }
    for (auto &group : groups) {
        auto &domain = *group.domain;
        if (group.backend == Backend::Cpu) {
            if (!sealed)
                RunCpuControl(domain);
            group.batch = JoltCpuQueries(*domain.cpuScene)
                              .GatherRigidbodyStates(group.cpuRequests, cpuFields, includeBoxes, triggers);
            const auto generation = domain.queryGeneration.load(std::memory_order_acquire);
            const auto &p = domain.cpuPublication;
            batch.sources.push_back({p.worldId, p.simulationEpoch, p.fixedStepIndex, generation});
            if (exports.empty() && (static_cast<uint32_t>(fields) & static_cast<uint32_t>(PhysicsStateFields::All)))
                for (const auto &state : group.batch.states)
                    domain.requestedMotion[state.bodyId] = {generation, state, fields};
            if (direct) {
                // The native query already wrote body and box rows in caller order.
                if (group.batch.boxCount > UINT32_MAX)
                    throw std::length_error("Physics shape aggregate exceeds device indexing");
                group.batch.sources = std::move(batch.sources);
                group.batch.sourceForBody.resize(bodies.size());
                return std::move(group.batch);
            }
        } else {
            const auto &publication = sealed ? *domain.nativeFixedPublication : InxPhyGpuQueryPublication(domain);
            const auto row = publication.WorldRow(domain.owner.id);
            const auto &identity = publication.worlds[row].identity;
            const auto generation = domain.queryGeneration.load(std::memory_order_acquire);
            auto &rows = group.batch;
            rows.bodies = group.bodies;
            rows.sources = {{identity.worldId, identity.simulationEpoch, identity.fixedStepIndex, generation}};
            rows.sourceForBody.resize(group.bodies.size());
            std::vector<uint32_t> ids;
            ids.reserve(group.bodies.size());
            for (const auto *body : group.bodies)
                ids.push_back(body->GetBodyId());
            group.motion = publication.GatherMotion(row, ids);
            group.gpuBoxes = includeBoxes ? publication.GatherBoxes(row, ids, triggers)
                                          : PhysicsGpuBoxExport{group.motion.poses, {}};
            rows.states.reserve(group.motion.bodies.size());
            rows.boxCount = group.gpuBoxes.boxes.size();
            const auto requested = group.gpuBoxes.boxes.empty() ? fields : MotionFieldsForBoxes(fields);
            const auto required = static_cast<uint32_t>(requested) & static_cast<uint32_t>(PhysicsStateFields::All);
            const auto observed =
                exports.empty() && required && (required & ~static_cast<uint32_t>(publication.observedFields)) == 0
                    ? publication.ObservedMotion(domain.owner.id)
                    : std::nullopt;
            if (observed) {
                const auto [begin, end] = *observed;
                const auto span = static_cast<size_t>(end - begin);
                auto &motion = group.motion.bodies;
                auto &missing = group.missingMotionRows;
                for (size_t index = 0; index < motion.size(); ++index) {
                    auto &body = motion[index];
                    const auto id = body.pose.id;
                    auto state = index < span ? begin + index : end;
                    if (state == end || state->bodyId != id) {
                        state = std::lower_bound(begin, end, id,
                                                 [](const auto &entry, auto bodyId) { return entry.bodyId < bodyId; });
                    }
                    if (state != end && state->bodyId == id) {
                        rows.states.push_back(*state);
                    } else {
                        rows.states.push_back({id, body.shapeRevision});
                        if (missing.size() != index)
                            motion[missing.size()] = std::move(body);
                        missing.push_back(index);
                    }
                }
                motion.resize(missing.size());
                if (motion.empty()) {
                    MaterializeStateBatch(domain, rows, group.gpuBoxes, fields, false);
                    if (domain.stickyFixedMotion && domain.stickyFixedMotion->bodies == ids)
                        domain.stickyFixedMotionSteps = 2;
                }
                if (missing.size() == rows.states.size())
                    missing.clear();
            }
            if (!group.motion.bodies.empty() && !sealed && exports.empty() && !includeBoxes && required != 0 &&
                !ids.empty()) {
                auto sortedIds = ids;
                if (!std::is_sorted(sortedIds.begin(), sortedIds.end()))
                    std::sort(sortedIds.begin(), sortedIds.end());
                sortedIds.erase(std::unique(sortedIds.begin(), sortedIds.end()), sortedIds.end());
                domain.stickyFixedMotion =
                    std::make_shared<PhysicsFixedMotionRows>(PhysicsFixedMotionRows{std::move(sortedIds), requested});
                domain.stickyFixedMotionEpoch = domain.owner.simulation.simulationEpoch;
                domain.stickyFixedMotionRevision = domain.bodyIdentityRevision;
                domain.stickyFixedMotionSteps = 2;
            }
            if (!observed) {
                for (const auto &body : group.motion.bodies)
                    rows.states.push_back({body.pose.id, body.shapeRevision});
            }
            batch.sources.push_back(rows.sources.front());
        }
    }
    if (exports.empty()) {
        // Worlds that share an accepted publication share its storage and transfer.
        struct MotionReadGroup
        {
            PhysicsGpuPoseSource poses;
            PhysicsStateFields fields;
            std::vector<Group *> groups;
            std::vector<PhysicsGpuMotionBinding> selected;
        };
        std::vector<MotionReadGroup> reads;
        std::unordered_map<const rhi::ComputeBuffer *, size_t> byPublication;
        for (auto &group : groups) {
            const bool boxMotion = !group.gpuBoxes.boxes.empty();
            if (group.backend == Backend::Cpu || group.motion.bodies.empty() ||
                (!boxMotion && !HasPhysicsStateField(fields, PhysicsStateFields::All)))
                continue;
            const auto &poses = group.motion.poses;
            const auto end = poses.firstRow + poses.bodyCount;
            if (end > UINT32_MAX / PhysicsGpuPoseSource::RowWords)
                throw std::length_error("GPU body motion readback exceeds published row indexing");
            const auto [entry, inserted] = byPublication.try_emplace(poses.states.get(), reads.size());
            if (inserted)
                reads.push_back({{poses.states, 0, 0}, fields, {}, {}});
            auto &read = reads[entry->second];
            read.poses.bodyCount = std::max(read.poses.bodyCount, static_cast<uint32_t>(end));
            read.groups.push_back(&group);
            if (boxMotion)
                read.fields = MotionFieldsForBoxes(read.fields);
            for (auto &motion : group.motion.bodies) {
                motion.pose.row += static_cast<uint32_t>(poses.firstRow);
                read.selected.push_back(std::move(motion));
            }
        }
        for (auto &group : reads) {
            PhysicsGpuMotionRead read;
            {
                FrameWorkOwner::Scope preparation(*m_gpuWork);
                auto &packer = const_cast<PhysicsWorld *>(this)->EnsureGpuRenderPoses();
                read = PhysicsGpuMotionRead::Prepare(*m_gpuHost, group.poses, std::move(group.selected), group.fields,
                                                     false, &packer);
            }
            RunPreparedWork(*group.groups.front()->domain, read.packet);
            FrameWorkOwner::Scope materialize(*m_gpuWork);
            auto states = read.Read();
            auto first = states.begin();
            for (auto *world : group.groups) {
                const auto last = first + world->motion.bodies.size();
                if (world->missingMotionRows.empty()) {
                    world->batch.states.assign(std::make_move_iterator(first), std::make_move_iterator(last));
                } else {
                    for (const auto row : world->missingMotionRows)
                        world->batch.states[row] = std::move(*first++);
                }
                MaterializeStateBatch(*world->domain, world->batch, world->gpuBoxes, fields);
                first = last;
            }
        }
        if (direct)
            return std::move(groups.front().batch);
    } else if (direct) {
        auto &group = groups.front();
        PhysicsGpuWork work;
        {
            FrameWorkOwner::Scope preparation(*m_gpuWork);
            ValidateStateExportOverlap(exports, group.batch.states.size(), group.batch.boxCount);
            std::vector<PhysicsDeviceQueryOutput> motionTargets, shapeTargets;
            for (const auto &binding : exports)
                (IsMotionExport(binding) ? motionTargets : shapeTargets).push_back(binding);
            auto &program = const_cast<PhysicsWorld *>(this)->EnsureGpuRenderPoses();
            auto motionWork = PrepareGpuStateExports(program, group.motion, motionTargets);
            auto shapeWork = PrepareGpuStateExports(program, group.gpuBoxes, shapeTargets);
            work = ContinuePhysicsGpuWork(std::move(motionWork),
                                          [work = std::move(shapeWork)]() mutable { return std::move(work); });
        }
        RunPreparedWork(*group.domain, std::move(work));
        return std::move(group.batch);
    }
    for (size_t source = 0; source < groups.size(); ++source) {
        auto &group = groups[source];
        for (size_t local = 0; local < group.indices.size(); ++local) {
            const auto row = group.indices[local];
            batch.states[row] = group.batch.states[local];
            batch.sourceForBody[row] = static_cast<uint32_t>(source);
        }
        if (!exports.empty())
            for (auto &box : group.gpuBoxes.boxes) {
                box.bodyIndex = static_cast<uint32_t>(group.indices[box.bodyIndex]);
                ++shapeCounts[box.bodyIndex];
            }
        for (auto box : group.batch.boxes) {
            box.bodyIndex = static_cast<uint32_t>(group.indices[box.bodyIndex]);
            ++shapeCounts[box.bodyIndex];
            boxes[box.bodyIndex].push_back(std::move(box));
        }
    }
    std::vector<uint64_t> shapeFirst(bodies.size());
    uint64_t boxCount = 0;
    for (size_t row = 0; row < bodies.size(); ++row) {
        shapeFirst[row] = boxCount;
        boxCount += shapeCounts[row];
        if (exports.empty())
            batch.boxes.insert(batch.boxes.end(), boxes[row].begin(), boxes[row].end());
    }
    if (boxCount > UINT32_MAX)
        throw std::length_error("Physics shape aggregate exceeds device indexing");
    batch.boxCount = static_cast<size_t>(boxCount);
    if (exports.empty())
        return batch;
    auto cpuTransfers = PrepareCpuStateExports(batch, cpuRows, boxes, shapeFirst, exports, includeBoxes);
    std::vector<PhysicsDeviceQueryOutput> motionTargets, shapeTargets;
    for (const auto &binding : exports)
        (IsMotionExport(binding) ? motionTargets : shapeTargets).push_back(binding);
    for (auto &target : motionTargets) {
        target.recordFirst = 0;
        target.recordCount = UINT32_MAX;
    }
    for (auto &target : shapeTargets) {
        target.recordFirst = 0;
        target.recordCount = UINT32_MAX;
    }
    struct DevicePublication
    {
        PhysicsDomain *domain;
        PhysicsGpuMotionExport motion;
        PhysicsGpuBoxExport boxes;
        std::vector<size_t> motionRows, boxRows;
    };
    struct ExportCursor
    {
        size_t publication = 0, body = 0, box = 0;
    };
    std::vector<DevicePublication> publications;
    std::vector<ExportCursor> cursors(groups.size());
    std::unordered_map<const rhi::ComputeBuffer *, size_t> byPublication;
    for (size_t index = 0; index < groups.size(); ++index) {
        const auto &group = groups[index];
        if (group.backend == Backend::Cpu)
            continue;
        const auto &source = group.motion.poses;
        const auto end = source.firstRow + source.bodyCount;
        if (end > UINT32_MAX / PhysicsGpuPoseSource::RowWords)
            throw std::invalid_argument("GPU state export exceeds published row indexing");
        const auto [entry, inserted] = byPublication.try_emplace(source.states.get(), publications.size());
        if (inserted) {
            const PhysicsGpuPoseSource shared{source.states, 0, 0};
            publications.push_back({group.domain, {shared, {}}, {shared, {}}, {}, {}});
        }
        auto &publication = publications[entry->second];
        publication.motion.poses.bodyCount = std::max(publication.motion.poses.bodyCount, static_cast<uint32_t>(end));
        publication.boxes.poses.bodyCount = publication.motion.poses.bodyCount;
        cursors[index].publication = entry->second;
    }
    // Visit caller rows once. Each shared publication gets a monotonic scatter
    // list, including when handles from several Worlds are interleaved.
    for (size_t row = 0; row < bodies.size(); ++row) {
        const auto index = batch.sourceForBody[row];
        auto &group = groups[index];
        if (group.backend == Backend::Cpu)
            continue;
        auto &cursor = cursors[index];
        auto &publication = publications[cursor.publication];
        const auto first = static_cast<uint32_t>(group.motion.poses.firstRow);
        if (!motionTargets.empty()) {
            auto body = std::move(group.motion.bodies[cursor.body++]);
            body.pose.row += first;
            publication.motion.bodies.push_back(std::move(body));
            publication.motionRows.push_back(row);
        }
        if (!shapeTargets.empty()) {
            auto shape = shapeFirst[row];
            while (cursor.box < group.gpuBoxes.boxes.size() && group.gpuBoxes.boxes[cursor.box].bodyIndex == row) {
                auto box = std::move(group.gpuBoxes.boxes[cursor.box++]);
                box.bodyRow += first;
                publication.boxes.boxes.push_back(std::move(box));
                publication.boxRows.push_back(static_cast<size_t>(shape++));
            }
        }
    }
    std::vector<std::pair<PhysicsDomain *, PhysicsGpuWork>> plannedExports;
    for (const auto &publication : publications) {
        auto &program = const_cast<PhysicsWorld *>(this)->EnsureGpuRenderPoses();
        auto motionWork = PrepareGpuStateExports(program, publication.motion, motionTargets, publication.motionRows);
        auto boxWork = PrepareGpuStateExports(program, publication.boxes, shapeTargets, publication.boxRows);
        auto work = ContinuePhysicsGpuWork(std::move(motionWork),
                                           [work = std::move(boxWork)]() mutable { return std::move(work); });
        if (work.packet || work.continueWork)
            plannedExports.emplace_back(publication.domain, std::move(work));
    }
    for (auto &planned : plannedExports)
        RunPreparedWork(*planned.first, std::move(planned.second));
    if (cpuTransfers)
        (void)cpuTransfers->Submit();
    for (size_t row = 0; row < cpuRows.size(); ++row) {
        if (cpuRows[row]) {
            const auto &state = batch.states[row];
            batch.states[row] = PhysicsBodyMotionState{state.bodyId, state.shapeRevision};
        }
    }
    return batch;
}

PhysicsRigidbodyStateBatch
PhysicsWorld::GatherRigidbodyStatesInBounds(const glm::vec3 &minimum, const glm::vec3 &maximum, uint32_t layers,
                                            bool triggers, PhysicsStateFields fields, bool includeBoxes,
                                            const std::vector<PhysicsDeviceQueryOutput> &exports) const
{
    const auto bodies = QueryRigidbodiesInBounds(minimum, maximum, layers, triggers);
    return GatherRigidbodyStateRows(bodies, fields, includeBoxes, triggers, exports, true);
}

const PhysicsBodyMotionState *PhysicsWorld::FindCachedMotionState(PhysicsDomain &domain, uint32_t id,
                                                                  PhysicsStateFields fields) const
{
    if (domain.stepPending && !domain.stepCompleted)
        return nullptr;
    if (domain.UsesGpu() && !domain.presentationPoseReadDepth && !IsFixedPublicationHeld(domain) &&
        !domain.retainingSceneTopology && HasPendingCpuAuthoring(domain)) {
        FlushAuthoring(domain);
    }
    const auto generation = domain.queryGeneration.load(std::memory_order_acquire);
    const auto covers = [fields](PhysicsStateFields available) {
        return (static_cast<uint32_t>(fields) & ~static_cast<uint32_t>(available)) == 0;
    };
    const auto cached = domain.requestedMotion.find(id);
    const auto &publication = domain.nativeFixedPublication;
    const bool cachedFields = cached != domain.requestedMotion.end() && cached->second.generation == generation &&
                              covers(cached->second.fields);
    const bool fixedFields = publication && covers(publication->observedFields);
    const bool poseOnly = ReadsOnlyPose(fields);
    const bool blockedByControl =
        !(domain.presentationPoseReadDepth && domain.presentationPoseReadGeneration == generation) &&
        !IsFixedPublicationHeld(domain) && HasDomainControl(domain, poseOnly);
    if (!cachedFields && !fixedFields)
        return nullptr;
    if (blockedByControl) {
        // A motion read on an unedited, previously published body must not force
        // a full device topology rebuild merely because unrelated debris or joints
        // were staged elsewhere in the world.
        if (!CanReadPublishedGpuDomainWithoutBarrier(domain) || HasBlockingGpuCommandForBody(domain, id, poseOnly))
            return nullptr;
    }
    const PhysicsBodyMotionState *base = nullptr;
    if (cachedFields) {
        base = &cached->second.state;
    } else if (const auto observed = publication->ObservedMotion(domain.owner.id)) {
        const auto [begin, end] = *observed;
        const auto state =
            std::lower_bound(begin, end, id, [](const auto &entry, auto bodyId) { return entry.bodyId < bodyId; });
        if (state != end && state->bodyId == id)
            base = state;
    }
    if (!base || (blockedByControl && !MatchesObservedBody(domain, *base)))
        return nullptr;
    if (domain.UsesGpu())
        EnrollHotTrackedBody(domain, id);
    return base;
}

std::vector<std::pair<Transform *, Rigidbody *>>
PhysicsWorld::CollectCpuPoseReads(const std::vector<Transform *> &requested, bool worldSpace) const
{
    auto &transforms = TransformECSStore::Instance();
    // Inherited author/cache maintenance deliberately reads stored CPU values.
    // A new demand boundary must not promote those existing suppressed reads.
    if (requested.empty() || !IsInitialized() || transforms.IsPhysicsPoseReadSuppressed())
        return {};
    std::vector<std::pair<Transform *, Rigidbody *>> physical;
    // Large render batches often share ancestors. One visit byte per live
    // slot costs less than a hash node per request, but a small query in a
    // large store should pay only for the transforms it actually touches.
    std::vector<uint8_t> visitsBySlot;
    std::unordered_map<Transform *, uint8_t> sparseVisits;
    if (transforms.Capacity() / (sizeof(void *) * 3) < requested.size())
        visitsBySlot.resize(transforms.Capacity());
    else
        sparseVisits.reserve(requested.size());
    std::unordered_set<Rigidbody *> selectedBodies;
    auto &physics = PhysicsECSStore::Instance();
    const auto collect = [&](auto &&self, Transform *transform, bool world) -> void {
        if (!transform)
            return;
        const uint8_t bit = world ? 2u : 1u;
        const auto handle = transform->GetECSHandle();
        const bool localSlot =
            !visitsBySlot.empty() && &transform->Store() == &transforms && transforms.IsValid(handle);
        auto &visits = localSlot ? visitsBySlot[handle.index] : sparseVisits[transform];
        if (visits & bit)
            return;
        visits |= bit;
        auto *object = transform->GetGameObject();
        if (!object || object->IsDestroying())
            return;
        // Local getters need parent affine data only for a stored world
        // override; ordinary stored local TRS must respect disabled/static
        // nearest-actor barriers instead of querying every higher ancestor.
        const bool needsParent =
            world || (transforms.IsFrameCacheActiveFor(handle) && transforms.HasFrameCacheWorldPoseOverride(handle));
        auto *parentObject = object->GetParent();
        if (needsParent && parentObject)
            self(self, parentObject->GetTransform(), true);
        auto actorHandle = physics.FindActor(object);
        // A world read has already collected every ancestor dependency, including
        // the nearest inherited actor. Walking that chain from each child again
        // makes deep presentation hierarchies quadratic. Local reads still need
        // their nearest-actor barrier, as do skipped parents during teardown.
        if (!physics.IsValid(actorHandle)) {
            if (needsParent && parentObject && !parentObject->IsDestroying() && parentObject->GetTransform())
                return;
            do {
                object = object->GetParent();
                if (!object)
                    return;
                actorHandle = physics.FindActor(object);
            } while (!physics.IsValid(actorHandle));
        }
        const auto &actor = physics.GetActor(actorHandle);
        auto *body = actor.rigidbody;
        const auto *entry = FindBodyRegistration(actor.bodyId);
        if (entry && entry->backend == Backend::Cpu) {
            if (auto *parent = object->GetParent())
                self(self, parent->GetTransform(), true);
            return;
        }
        if (!entry || entry->backend != Backend::Gpu || !body || entry->rigidbody != body->GetECSHandle())
            return;
        // This is the real lazy Transform dependency, including kinematic
        // ancestors/bones that normal getters also query. No world body scan.
        if (body && !object->IsDestroying() && body->IsEnabled() && !body->IsDestroyed() &&
            actor.bodyId != UINT32_MAX && !actor.sceneSuspended && actor.runtimeWorld &&
            actor.runtimeWorld->simulation.isPlaying && selectedBodies.insert(body).second) {
            // Applying this actual body's sampled world pose requires its
            // parent's affine transform, even for an eventual local consumer.
            if (auto *parent = object->GetParent())
                self(self, parent->GetTransform(), true);
            physical.push_back({object->GetTransform(), body});
        }
    };
    for (auto *transform : requested)
        collect(collect, transform, worldSpace);
    return physical;
}

PhysicsPresentationPoseReadScope::PhysicsPresentationPoseReadScope()
{
    auto &world = PhysicsWorld::Instance();
    world.RequireOwnerThread();
    m_domain = &world.CurrentDomain();
    if (m_domain->presentationPoseReadDepth++ == 0)
        m_domain->presentationPoseReadGeneration = m_domain->queryGeneration.load(std::memory_order_acquire);
}

PhysicsPresentationPoseReadScope::~PhysicsPresentationPoseReadScope()
{
    --m_domain->presentationPoseReadDepth;
}

bool PhysicsWorld::ServicePresentationPoseReads(const std::vector<Transform *> &world,
                                                const std::vector<Transform *> &local)
{
    RequireOwnerThread();
    auto &domain = CurrentDomain();
    RequireHealthyStep(domain);
    if (!m_initialized || !domain.UsesGpu())
        return true;
    auto dependencies = CollectCpuPoseReads(world, true);
    auto localDependencies = CollectCpuPoseReads(local, false);
    dependencies.insert(dependencies.end(), localDependencies.begin(), localDependencies.end());
    if (dependencies.empty())
        return true;
    if ((domain.stepPending && !domain.stepCompleted) || HasDomainControl(domain))
        return false;
    std::vector<Rigidbody *> bodies;
    bodies.reserve(dependencies.size());
    for (const auto &entry : dependencies)
        bodies.push_back(entry.second);
    return ServicePresentationPoseReads(domain, bodies);
}

bool PhysicsWorld::ServicePresentationPoseReads(PhysicsDomain &domain, const std::vector<Rigidbody *> &bodies)
{
    if (bodies.empty())
        return true;
    if (domain.retiring || !m_gpuWork->IsActive() || !m_gpuWork->IsAccepting() || m_gpuWork->ServiceRemaining() <= 0 ||
        !m_gpuWork->ResourceRemaining(FrameWorkResource::Cpu))
        return false;
    constexpr auto fields = PresentationPoseFields;
    if (const auto job = domain.presentationPoseReads) {
        if (!m_gpuPublicationReader->Poll(*job->request))
            return false;
        domain.presentationPoseReads.reset();
        if (job->nativePublication != domain.nativeFixedPublication ||
            job->generation != domain.queryGeneration.load(std::memory_order_acquire))
            return false;
        FrameWorkOwner::Scope materialize(*m_gpuWork);
        for (const auto &state : job->read.Read())
            domain.requestedMotion[state.bodyId] = {job->generation, state, fields};
    }
    std::vector<Rigidbody *> missing;
    std::unordered_set<Rigidbody *> selected;
    for (auto *body : bodies) {
        if (&DomainForComponent(*body) != &domain)
            throw std::logic_error("Presentation pose dependencies must belong to the selected World");
        if (selected.insert(body).second && !FindCachedMotionState(domain, body->GetBodyId(), fields))
            missing.push_back(body);
    }
    if (missing.empty())
        return true;
    if (!domain.nativeFixedPublication)
        return false;
    auto job = std::make_shared<PhysicsDomain::PresentationPoseReads>();
    job->nativePublication = domain.nativeFixedPublication;
    job->generation = domain.queryGeneration.load(std::memory_order_acquire);
    FrameWorkOwner::Scope preparation(*m_gpuWork);
    std::vector<uint32_t> ids;
    ids.reserve(missing.size());
    for (const auto *body : missing)
        ids.push_back(body->GetBodyId());
    auto motion = job->nativePublication->GatherMotion(job->nativePublication->WorldRow(domain.owner.id), ids);
    job->read = PhysicsGpuMotionRead::Prepare(*m_gpuHost, motion.poses, std::move(motion.bodies), fields);
    job->request = EnsureGpuPublicationReader().Enqueue(job->read.packet);
    domain.presentationPoseReads = std::move(job);
    return false;
}

void PhysicsWorld::PrepareCpuPoseReads(const std::vector<Transform *> &requested, bool worldSpace)
{
    const auto physical = CollectCpuPoseReads(requested, worldSpace);
    if (physical.empty())
        return;
    RequireOwnerThread();

    constexpr auto fields = static_cast<PhysicsStateFields>(static_cast<uint32_t>(PhysicsStateFields::Position) |
                                                            static_cast<uint32_t>(PhysicsStateFields::Rotation));
    std::vector<Rigidbody *> missing;
    missing.reserve(physical.size());
    for (const auto &entry : physical) {
        auto *body = entry.second;
        auto &domain = DomainForComponent(*body);
        RequireHealthyStep(domain);
        if (!FindCachedMotionState(domain, body->GetBodyId(), fields))
            missing.push_back(body);
    }
    if (!missing.empty()) {
        if (CurrentDomain().presentationPoseReadDepth)
            throw PhysicsPresentationPosePending{};
        (void)GatherRigidbodyStates(missing, fields, false, false);
    }

    // Batch queries fill the existing per-domain requestedMotion cache. Apply
    // it through the normal parent-first path, retaining all author/pending/
    // FreezeRotation and health guards. This is still outside the read scope:
    // a real intervening geometry control must be observed, never suppressed.
    for (const auto &entry : physical)
        EnsureCpuPhysicsPose(*entry.first);
}

PhysicsBodyMotionState PhysicsWorld::ReadMotionState(PhysicsDomain &domain, uint32_t id, PhysicsStateFields fields,
                                                     bool *sleeping) const
{
    RequireOwnerThread();
    RequireHealthyStep(domain);
    if (!sleeping)
        if (const auto *cached = FindCachedMotionState(domain, id, fields))
            return *cached;
    if (!sleeping && domain.presentationPoseReadDepth)
        throw PhysicsPresentationPosePending{};
    if (!domain.UsesGpu()) {
        (void)ReadBodyBackend(domain, id);
        RunCpuControl(domain);
        const auto state = domain.cpuScene->ReadMotionState(id, fields, sleeping);
        if (static_cast<uint32_t>(fields) & static_cast<uint32_t>(PhysicsStateFields::All))
            domain.requestedMotion[id] = {domain.queryGeneration.load(std::memory_order_acquire), state, fields};
        return state;
    }
    EnrollHotTrackedBody(domain, id);
    constexpr uint32_t kFastMotionCacheFields = static_cast<uint32_t>(PhysicsStateFields::Position) |
                                                static_cast<uint32_t>(PhysicsStateFields::Rotation) |
                                                static_cast<uint32_t>(PhysicsStateFields::CenterOfMass) |
                                                static_cast<uint32_t>(PhysicsStateFields::LinearVelocity) |
                                                static_cast<uint32_t>(PhysicsStateFields::AngularVelocity);
    if (!sleeping && !IsFixedPublicationHeld(domain)) {
        const_cast<PhysicsWorld *>(this)->CompleteDomainStep(domain);
        if (!IsFixedPublicationHeld(domain) && !domain.retainingSceneTopology && HasPendingCpuAuthoring(domain))
            FlushAuthoring(domain);
    }
    const bool poseOnly = !sleeping && ReadsOnlyPose(fields);
    const bool hasAnyBodyCommand = !sleeping && HasBlockingGpuCommandForBody(domain, id, false);
    auto readFields = static_cast<uint32_t>(fields);
    if (!sleeping && !hasAnyBodyCommand)
        readFields |= kFastMotionCacheFields;
    else if (readFields & static_cast<uint32_t>(PresentationPoseFields))
        readFields |= static_cast<uint32_t>(PresentationPoseFields);
    const auto requested = static_cast<PhysicsStateFields>(readFields);
    const bool canUseCurrentPublication =
        !sleeping && domain.nativeFixedPublication &&
        domain.nativeFixedPublication->WorldState(domain.owner.id).identity.simulationEpoch ==
            domain.owner.simulation.simulationEpoch &&
        !(domain.stepPending && !domain.stepCompleted) &&
        (IsFixedPublicationHeld(domain) || !HasDomainControl(domain, poseOnly) ||
         (CanReadPublishedGpuDomainWithoutBarrier(domain) && !HasBlockingGpuCommandForBody(domain, id, poseOnly) &&
          MatchesPublishedGpuBody(domain, id)));
    if (!canUseCurrentPublication)
        PrepareInxPhyGpuQueries({&domain}, poseOnly);
    const auto &publication = InxPhyGpuQueryPublication(domain);
    const auto generation = domain.queryGeneration.load(std::memory_order_acquire);
    auto motion = publication.GatherMotion(publication.WorldRow(domain.owner.id), {id});
    const auto read = PhysicsGpuMotionRead::Prepare(*m_gpuHost, motion.poses, std::move(motion.bodies), requested,
                                                    sleeping != nullptr);
    if (read.packet)
        RunPreparedWork(domain, read.packet);
    FrameWorkOwner::Scope materialize(*m_gpuWork);
    std::vector<bool> activity;
    const auto results = read.Read(sleeping ? &activity : nullptr);
    if (sleeping)
        *sleeping = activity.front();
    if (readFields & static_cast<uint32_t>(PhysicsStateFields::All)) {
        if (domain.requestedMotion.bucket_count() < results.size())
            domain.requestedMotion.reserve(results.size());
        for (const auto &item : results)
            domain.requestedMotion[item.bodyId] = {generation, item, requested};
    }
    return results.front();
}
PhysicsBodyMotionState PhysicsWorld::GetBodyMotionState(uint32_t id, PhysicsStateFields fields) const
{
    auto &domain = DomainForBody(id);
    return ReadMotionState(domain, id, fields);
}
glm::vec3 PhysicsWorld::GetBodyPosition(uint32_t id) const
{
    auto &domain = DomainForBody(id);
    return ReadMotionState(domain, id, PhysicsStateFields::Position).position;
}
glm::quat PhysicsWorld::GetBodyRotation(uint32_t id) const
{
    auto &domain = DomainForBody(id);
    return ReadMotionState(domain, id, PhysicsStateFields::Rotation).rotation;
}
glm::vec3 PhysicsWorld::GetBodyCenterOfMassPosition(uint32_t id) const
{
    auto &domain = DomainForBody(id);
    return ReadMotionState(domain, id, PhysicsStateFields::CenterOfMass).centerOfMass;
}
glm::vec3 PhysicsWorld::GetBodyLinearVelocity(uint32_t id) const
{
    auto &domain = DomainForBody(id);
    return ReadMotionState(domain, id, PhysicsStateFields::LinearVelocity).linearVelocity;
}
glm::vec3 PhysicsWorld::GetBodyAngularVelocity(uint32_t id) const
{
    auto &domain = DomainForBody(id);
    return ReadMotionState(domain, id, PhysicsStateFields::AngularVelocity).angularVelocity;
}
glm::vec3 PhysicsWorld::GetBodyPrincipalInertia(uint32_t id) const
{
    RequireOwnerThread();
    auto &domain = DomainForBody(id);
    if (domain.UsesGpu()) {
        const auto &state = ReadInxPhyGpuQueryPublication(domain);
        const auto d = state.GatherMotion(state.WorldRow(domain.owner.id), {id}).bodies.front().inverseInertia;
        if (glm::any(glm::lessThanEqual(d, glm::vec3(0))))
            throw std::logic_error("Rigidbody has no accepted positive principal inertia");
        return glm::vec3(1.0f) / d;
    }
    (void)ReadBodyBackend(domain, id);
    RunCpuControl(domain);
    const auto inertia = domain.cpuScene->GetAcceptedMass(id).inverse.Reciprocal();
    return {inertia.GetX(), inertia.GetY(), inertia.GetZ()};
}

glm::quat PhysicsWorld::GetBodyPrincipalInertiaRotation(uint32_t id) const
{
    RequireOwnerThread();
    auto &domain = DomainForBody(id);
    if (domain.UsesGpu()) {
        const auto &publication = ReadInxPhyGpuQueryPublication(domain);
        return publication.GatherMotion(publication.WorldRow(domain.owner.id), {id}).bodies.front().inertiaFrame;
    }
    (void)ReadBodyBackend(domain, id);
    RunCpuControl(domain);
    const auto q = domain.cpuScene->GetAcceptedMass(id).axes;
    return {q.GetW(), q.GetX(), q.GetY(), q.GetZ()};
}

glm::mat3 PhysicsWorld::GetBodyWorldSpaceInertiaTensor(uint32_t id) const
{
    auto &domain = DomainForBody(id);
    return ReadMotionState(domain, id, PhysicsStateFields::InverseInertia).inertia;
}

bool PhysicsWorld::PrepareRaycastBatchQuery() const
{
    if (m_ownerThreadId != std::thread::id{} && m_ownerThreadId != std::this_thread::get_id())
        return false;
    auto &domain = CurrentDomain();
    if (domain.UsesGpu())
        (void)ReadInxPhyGpuQueryPublication(domain);
    else
        SealSpatialQuery(domain);
    return true;
}
std::shared_ptr<PhysicsCpuRaycastEpoch> PhysicsWorld::CaptureCpuRaycastBatchQuery() const
{
    auto &domain = CurrentDomain();
    RequireHealthyStep(domain);
    if (domain.UsesGpu())
        return {};
    return std::make_shared<PhysicsCpuRaycastEpoch>(domain.cpuScene, domain.queryGeneration);
}
void PhysicsWorld::RaycastBatch(const float *origins, const float *directions, size_t count, float maximum,
                                RaycastHit *hits, uint8_t *mask, uint32_t layers, bool triggers, uint64_t *generation,
                                RaycastBatchProfile *profile) const
{
    if (count) {
        auto &domain = CurrentDomain();
        if (!domain.UsesGpu())
            SealSpatialQuery(domain);
    }
    const auto cpuEpoch = count != 0 ? CaptureCpuRaycastBatchQuery() : nullptr;
    RaycastBatchPublished(origins, directions, count, maximum, hits, mask, layers, triggers, generation, profile, false,
                          cpuEpoch);
}

void PhysicsWorld::RaycastBatchPublished(const float *origins, const float *directions, size_t count, float maximum,
                                         RaycastHit *hits, uint8_t *mask, uint32_t layers, bool triggers,
                                         uint64_t *generation, RaycastBatchProfile *profile, bool directionsNormalized,
                                         const std::shared_ptr<PhysicsCpuRaycastEpoch> &cpuEpoch) const
{
    if (profile)
        *profile = {};
    const auto resolveOwnerHitTargets = [&]() {
        if (directionsNormalized ||
            (m_ownerThreadId != std::thread::id{} && m_ownerThreadId != std::this_thread::get_id()))
            return;
        for (size_t i = 0; i < count; ++i) {
            if (mask[i]) {
                hits[i].collider = hits[i].target.GetCollider();
                hits[i].gameObject = hits[i].target.GetGameObject();
            }
        }
    };
    if (cpuEpoch) {
        if (cpuEpoch->scene) {
            JoltCpuQueries(*cpuEpoch->scene)
                .RaycastBatch(origins, directions, count, maximum, hits, mask, {layers, triggers}, profile);
            resolveOwnerHitTargets();
        } else {
            if (count && (!origins || !directions || !hits || !mask || count > UINT32_MAX))
                throw std::invalid_argument("Raycast batch requires valid arrays within the query index range");
            for (size_t i = 0; i < count; ++i) {
                const auto offset = i * 3;
                ValidateRayInput({origins[offset], origins[offset + 1], origins[offset + 2]},
                                 {directions[offset], directions[offset + 1], directions[offset + 2]}, maximum);
            }
            std::fill_n(hits, count, RaycastHit{});
            std::fill_n(mask, count, uint8_t{0});
        }
        if (generation)
            *generation = cpuEpoch->generation;
        return;
    }
    auto &domain = CurrentDomain();
    if (count == 0) {
        if (generation)
            *generation = domain.queryGeneration.load(std::memory_order_acquire);
        return;
    }
    RequireOwnerThread();
    RequireHealthyStep(domain);
    if (!origins || !directions || !hits || !mask || count > UINT32_MAX)
        throw std::invalid_argument("Raycast batch requires valid arrays within the query index range");

    if (domain.UsesGpu()) {
        const auto &publication = ReadInxPhyGpuQueryPublication(domain);
        const auto rays = PackSceneRays(origins, directions, count, maximum, layers, triggers);
        const auto batch =
            domain.nativeRuntime->PrepareRaycast(publication, publication.WorldRow(domain.owner.id), rays, true);
        RunPreparedWork(domain, batch.query.packet);
        FrameWorkOwner::Scope materialize(*m_gpuWork);
        auto nativeHits = batch.ReadHostHits();
        for (size_t i = 0; i < count; ++i) {
            mask[i] = nativeHits[i].bodyId != UINT32_MAX;
            hits[i] = std::move(nativeHits[i]);
            if (profile && mask[i])
                ++profile->publishedHits;
        }
    } else if (domain.cpuScene) {
        const std::shared_lock queryRead(domain.cpuScene->QueryMutex());
        JoltCpuQueries(*domain.cpuScene)
            .RaycastBatch(origins, directions, count, maximum, hits, mask, {layers, triggers}, profile);
        resolveOwnerHitTargets();
    } else {
        for (size_t i = 0; i < count; ++i) {
            const auto offset = i * 3;
            ValidateRayInput({origins[offset], origins[offset + 1], origins[offset + 2]},
                             {directions[offset], directions[offset + 1], directions[offset + 2]}, maximum);
        }
        std::fill_n(hits, count, RaycastHit{});
        std::fill_n(mask, count, uint8_t{0});
    }
    if (generation)
        *generation = domain.queryGeneration.load(std::memory_order_acquire);
}

PhysicsRigidbodyBatchSource PhysicsWorld::RaycastInto(const float *origins, const float *directions, size_t count,
                                                      float maximum, const PhysicsDeviceRayOutputs &outputs,
                                                      uint32_t layers, bool triggers) const
{
    if ((count && (!origins || !directions)) || count > UINT32_MAX)
        throw std::invalid_argument("Raycast batch requires valid arrays within the query index range");
    return ExportRaycastBatch(PackSceneRays(origins, directions, count, maximum, layers, triggers), nullptr, outputs);
}

PhysicsRigidbodyBatchSource PhysicsWorld::RaycastInto(const PhysicsDeviceBufferRange &origins,
                                                      const PhysicsDeviceBufferRange &directions, size_t count,
                                                      float maximum, const PhysicsDeviceRayOutputs &outputs,
                                                      uint32_t layers, bool triggers) const
{
    if (count > UINT32_MAX || !std::isfinite(maximum) || maximum <= 0)
        throw std::invalid_argument("GPU raycast requires a valid count and positive finite maximum distance");
    const physics::inxphygpu::InxPhyGpuDeviceRays rays{origins, directions, static_cast<uint32_t>(count), maximum,
                                                       SceneRayFilter(layers, triggers)};
    return ExportRaycastBatch({}, &rays, outputs);
}

PhysicsRigidbodyBatchSource PhysicsWorld::ExportRaycastBatch(const std::vector<physics::inxphygpu::InxPhyGpuRay> &host,
                                                             const physics::inxphygpu::InxPhyGpuDeviceRays *device,
                                                             const PhysicsDeviceRayOutputs &outputs) const
{
    RequireOwnerThread();
    auto &domain = CurrentDomain();
    RequireHealthyStep(domain);
    if (!domain.UsesGpu())
        throw std::invalid_argument("Device raycast output requires a GPU physics scene");
    const auto &publication = ReadInxPhyGpuQueryPublication(domain);
    if (device ? device->count != 0 : !host.empty()) {
        const auto row = publication.WorldRow(domain.owner.id);
        const auto batch = device ? domain.nativeRuntime->PrepareDeviceRaycast(publication, row, *device, &outputs)
                                  : domain.nativeRuntime->PrepareRaycast(publication, row, host, false, &outputs);
        RunPreparedWork(domain, batch.query.packet);
    }
    const auto &identity = publication.WorldState(domain.owner.id).identity;
    return {identity.worldId, identity.simulationEpoch, identity.fixedStepIndex,
            domain.queryGeneration.load(std::memory_order_acquire)};
}

bool PhysicsWorld::Raycast(const glm::vec3 &origin, const glm::vec3 &direction, float maximum, RaycastHit &hit,
                           uint32_t layers, bool triggers) const
{
    auto &domain = CurrentDomain();
    if (domain.UsesGpu()) {
        const auto &publication = ReadInxPhyGpuQueryPublication(domain);
        const auto ray = PackSceneRay(origin, direction, maximum, SceneRayFilter(layers, triggers));
        const auto batch =
            domain.nativeRuntime->PrepareRaycast(publication, publication.WorldRow(domain.owner.id), {ray}, true);
        RunPreparedWork(domain, batch.query.packet);
        FrameWorkOwner::Scope materialize(*m_gpuWork);
        hit = batch.ReadHostHit();
    } else {
        ValidateRayInput(origin, direction, maximum);
        SealSpatialQuery(domain);
        if (!domain.cpuScene) {
            hit = {};
            return false;
        }
        const std::shared_lock queryRead(domain.cpuScene->QueryMutex());
        if (!JoltCpuQueries(*domain.cpuScene).Raycast(origin, direction, maximum, hit, {layers, triggers})) {
            hit = {};
            return false;
        }
    }
    if (hit.bodyId == UINT32_MAX)
        return false;
    hit.collider = hit.target.GetCollider();
    hit.gameObject = hit.target.GetGameObject();
    return true;
}

bool PhysicsWorld::SamplePointerHover(const glm::vec3 &origin, const glm::vec3 &direction, uint32_t layers,
                                      RaycastHit &hit)
{
    constexpr float maximum = 1000.0f;
    RequireOwnerThread();
    auto &domain = CurrentDomain();
    RequireHealthyStep(domain);
    hit = {};
    if (!domain.UsesGpu()) {
        if (!domain.cpuScene)
            return true;
        // The fixed step owns the write guard until its query state is
        // published. Do not make input wait for it just to update hover.
        if (domain.cpuFixedQueryWrite)
            return false;
        const std::shared_lock queryRead(domain.cpuScene->QueryMutex(), std::try_to_lock);
        if (!queryRead)
            return false;
        (void)JoltCpuQueries(*domain.cpuScene).Raycast(origin, direction, maximum, hit, {layers, true});
        return true;
    }

    auto &read = domain.pointerHover;
    const auto publication = domain.nativeFixedPublication;
    if (!publication ||
        publication->WorldState(domain.owner.id).identity.simulationEpoch != domain.owner.simulation.simulationEpoch) {
        CancelPointerHover();
        return true;
    }
    const PhysicsDomain::PointerHoverRead::Sample newest{origin, direction, layers,
                                                         domain.queryGeneration.load(std::memory_order_acquire)};
    bool ready = false;
    if (read) {
        if (read->request) {
            if (!GpuPublicationReader::Ready(*read->request))
                return false;
            FrameWorkOwner::Scope materialize(*m_gpuWork);
            read->hit = read->batch.ReadHostHit();
            read->batch = {};
            read->request.reset();
            hit = read->hit;
            ready = true;
        }
        if (read->sample == newest) {
            hit = read->hit;
            return true;
        }
    } else {
        read = std::make_shared<PhysicsDomain::PointerHoverRead>();
    }

    const auto ray = PackSceneRay(origin, direction, maximum, SceneRayFilter(layers, true));
    read->sample = newest;
    read->batch =
        domain.nativeRuntime->PrepareRaycast(*publication, publication->WorldRow(domain.owner.id), {ray}, true);
    read->request = EnsureGpuPublicationReader().Enqueue(read->batch.query.packet);
    return ready;
}

void PhysicsWorld::CancelPointerHover() noexcept
{
    auto &read = CurrentDomain().pointerHover;
    if (read)
        GpuPublicationReader::Cancel(read->request);
    read.reset();
}

Rigidbody *PhysicsWorld::FindRigidbodyByBodyId(uint32_t id) const
{
    const auto *registration = FindBodyRegistration(id);
    const auto &store = PhysicsECSStore::Instance();
    if (!registration || !store.IsValid(registration->rigidbody))
        return nullptr;
    const auto &body = store.GetRigidbody(registration->rigidbody);
    return body.actorHandle == registration->actor ? body.owner : nullptr;
}

std::optional<PhysicsPenetrationResult> PhysicsWorld::ComputePenetration(const Collider &a, const glm::vec3 &positionA,
                                                                         const glm::quat &rotationA, const Collider &b,
                                                                         const glm::vec3 &positionB,
                                                                         const glm::quat &rotationB) const
{
    auto &domain = CurrentDomain();
    RequireOwnerThread();
    if (&DomainForComponent(a) != &domain || &DomainForComponent(b) != &domain)
        throw std::invalid_argument("Collider penetration requires both colliders in the queried physics world");
    if (!domain.UsesGpu())
        return JoltCpuQueries::ComputePenetration(a, positionA, rotationA, b, positionB, rotationB);
    RequireHealthyStep(domain);
    (void)Vector(positionA);
    (void)Vector(positionB);
    const auto qA = Rotation(rotationA), qB = Rotation(rotationB);
    const TransformECSStore::PhysicsPoseReadScope authored(TransformECSStore::Instance());
    const auto first = a.CreateJoltShape(), second = b.CreateJoltShape();
    if (!first || !second)
        throw std::runtime_error("Collider geometry is not ready for an explicit geometry query");
    using namespace physics::inxphygpu;
    const auto words = CookInxPhyGpuPair({*first, positionA, {qA.w, qA.x, qA.y, qA.z}},
                                         {*second, positionB, {qB.w, qB.x, qB.y, qB.z}});
    if (words.empty())
        return std::nullopt;
    if (!m_gpuHost || !m_gpuWork)
        throw std::runtime_error("GPU physics requires engine compute services");
    FrameWorkOwner::Scope materialize(*m_gpuWork);
    auto &host = *m_gpuHost;
    if (!m_gpuPairQuery)
        m_gpuPairQuery = std::make_unique<InxPhyGpuPairQuery>(host, PhysicsShaderTarget(host));
    auto query = m_gpuPairQuery->Prepare(host, words);
    (void)query->Submit();
    std::array<ModelVector, 3> hit;
    query->Readback(0)->ReadInto(hit.data(), sizeof(hit));
    if (hit[0][3] < 0.0f)
        throw std::runtime_error("inxphygpu could not resolve collider penetration");
    if (hit[0][3] == 0.0f)
        return std::nullopt;
    const auto vector = [](const auto &row) { return glm::vec3(row[0], row[1], row[2]); };
    return PhysicsPenetrationResult{vector(hit[0]), hit[0][3], positionA + vector(hit[1]), positionA + vector(hit[2])};
}
bool PhysicsWorld::RaycastCollider(const Collider &collider, const glm::vec3 &origin, const glm::vec3 &direction,
                                   float maximum, RaycastHit &hit) const
{
    auto &domain = DomainForComponent(collider);
    ValidateRayInput(origin, direction, maximum);
    if (domain.UsesGpu()) {
        hit = {};
        const auto &publication = ReadInxPhyGpuQueryPublication(domain);
        const float coordinates[]{origin.x, origin.y, origin.z}, axes[]{direction.x, direction.y, direction.z};
        const auto rays = PackSceneRays(coordinates, axes, 1, maximum, UINT32_MAX, true);
        const auto batch = domain.nativeRuntime->PrepareColliderRaycast(
            publication, publication.WorldRow(domain.owner.id), ColliderBodyIdentity(collider),
            collider.GetComponentID(), collider.GetLifetimeGeneration(), rays.front());
        if (!batch.query.packet)
            return false;
        RunPreparedWork(domain, batch.query.packet);
        FrameWorkOwner::Scope materialize(*m_gpuWork);
        hit = batch.ReadHostHits().front();
        return hit.bodyId != UINT32_MAX;
    }
    RunCpuControl(domain);
    const auto id = ColliderBodyIdentity(collider);
    hit = {};
    if (!FindBodyRegistration(id))
        return false;
    (void)ReadBodyBackend(domain, id);
    RunCpuControl(domain);
    const JoltCpuQueries::ColliderIdentity target{collider.GetComponentID(), collider.GetLifetimeGeneration()};
    return JoltCpuQueries(*domain.cpuScene).Raycast(origin, direction, maximum, hit, {UINT32_MAX, true, target});
}

glm::vec3 PhysicsWorld::ClosestPointOnCollider(const Collider &collider, const glm::vec3 &point) const
{
    auto &domain = DomainForComponent(collider);
    (void)Vector(point);
    if (!collider.IsEnabled() || !collider.GetGameObject() || !collider.GetGameObject()->IsActiveInHierarchy())
        return point;
    using namespace physics::inxphygpu;
    const auto materialize = [&](const std::shared_ptr<rhi::PreparedComputeBatch> &result) {
        if (!result)
            throw std::runtime_error("Active Collider has no accepted geometry for a closest-point query");
        FrameWorkOwner::Scope scope(*m_gpuWork);
        ModelVector record;
        result->Readback(0)->ReadInto(record.data(), sizeof(record));
        if (record[3] < 0.0f)
            throw std::runtime_error("Active Collider has no accepted geometry for a closest-point query");
        return glm::vec3(record[0], record[1], record[2]);
    };
    const auto *mesh = dynamic_cast<const MeshCollider *>(&collider);
    if (domain.UsesGpu()) {
        const auto &publication = ReadInxPhyGpuQueryPublication(domain);
        const auto row = publication.WorldRow(domain.owner.id);
        const auto result = domain.nativeRuntime->PrepareClosestPoint(
            publication, row, ColliderBodyIdentity(collider), collider.GetComponentID(),
            collider.GetLifetimeGeneration(), {point.x, point.y, point.z, 0.0f}, mesh && mesh->IsPublishedMeshClosed());
        if (result)
            RunPreparedWork(domain, result);
        return materialize(result);
    }
    SealSpatialQuery(domain);
    const auto id = ColliderBodyIdentity(collider);
    if (!FindBodyRegistration(id))
        throw std::runtime_error("Active Collider has no accepted geometry for a closest-point query");
    if (domain.cpuScene) {
        const auto closest =
            JoltCpuQueries(*domain.cpuScene)
                .ClosestPoint(id, {collider.GetComponentID(), collider.GetLifetimeGeneration()}, point);
        if (!closest)
            throw std::runtime_error("Active Collider has no accepted geometry for a closest-point query");
        return *closest;
    }
    throw std::runtime_error("Active Collider has no accepted geometry for a closest-point query");
}

std::vector<RaycastHit> PhysicsWorld::RaycastAll(const glm::vec3 &origin, const glm::vec3 &direction, float maximum,
                                                 uint32_t layers, bool triggers) const
{
    auto &domain = CurrentDomain();
    ValidateRayInput(origin, direction, maximum);
    constexpr uint32_t capacity = 32;
    const auto order = [](const RaycastHit &a, const RaycastHit &b) {
        return std::tie(a.distance, a.bodyId, a.subShapeId) < std::tie(b.distance, b.bodyId, b.subShapeId);
    };
    if (domain.UsesGpu()) {
        const auto &publication = ReadInxPhyGpuQueryPublication(domain);
        const float coordinates[]{origin.x, origin.y, origin.z}, axes[]{direction.x, direction.y, direction.z};
        const auto rays = PackSceneRays(coordinates, axes, 1, maximum, layers, triggers);
        uint32_t count = 0;
        const auto read = [&](uint32_t limit) {
            const auto batch = domain.nativeRuntime->PrepareRaycast(publication, publication.WorldRow(domain.owner.id),
                                                                    rays, true, nullptr, limit);
            RunPreparedWork(domain, batch.query.packet);
            FrameWorkOwner::Scope materialize(*m_gpuWork);
            return batch.ReadHostHits(&count);
        };
        auto hits = read(capacity);
        if (count > capacity)
            hits = read(count);
        std::sort(hits.begin(), hits.end(), order);
        return hits;
    }
    SealSpatialQuery(domain);
    if (domain.cpuScene)
        return JoltCpuQueries(*domain.cpuScene).RaycastAll(origin, direction, maximum, {layers, triggers});
    return {};
}

std::vector<Collider *> PhysicsWorld::OverlapSphere(const glm::vec3 &center, float radius, uint32_t layers,
                                                    bool triggers) const
{
    auto &domain = CurrentDomain();
    return QueryColliders(domain, PhysicsQuerySphere{center, radius}, layers, triggers);
}
std::vector<Collider *> PhysicsWorld::OverlapBox(const glm::vec3 &center, const glm::vec3 &halfExtents,
                                                 const glm::quat &rotation, uint32_t layers, bool triggers) const
{
    auto &domain = CurrentDomain();
    return QueryColliders(domain, PhysicsQueryBox{center, halfExtents, rotation}, layers, triggers);
}
std::vector<Collider *> PhysicsWorld::OverlapCapsule(const glm::vec3 &a, const glm::vec3 &b, float radius,
                                                     uint32_t layers, bool triggers) const
{
    auto &domain = CurrentDomain();
    return QueryColliders(domain, PhysicsQueryCapsule{a, b, radius}, layers, triggers);
}

std::vector<Rigidbody *> PhysicsWorld::QueryRigidbodiesInBounds(const glm::vec3 &minimum, const glm::vec3 &maximum,
                                                                uint32_t layers, bool triggers) const
{
    auto &domain = CurrentDomain();
    (void)Vector(minimum);
    (void)Vector(maximum);
    if (glm::any(glm::greaterThan(minimum, maximum)))
        throw std::invalid_argument("Physics query bounds require minimum <= maximum");
    if (domain.UsesGpu()) {
        const auto &publication = ReadInxPhyGpuQueryPublication(domain);
        const auto row = publication.WorldRow(domain.owner.id);
        const auto query =
            domain.nativeRuntime->PrepareBodyBounds(publication, row, {minimum.x, minimum.y, minimum.z, 0},
                                                    {maximum.x, maximum.y, maximum.z, 0}, layers, triggers);
        if (!query.query.packet)
            return {};
        RunPreparedWork(domain, query.query.packet);
        FrameWorkOwner::Scope materialize(*m_gpuWork);
        auto &store = *domain.owner.stores.physics;
        std::vector<Rigidbody *> bodies;
        for (const auto id : query.ReadHostBodyIds())
            if (const auto *entry = FindBodyRegistration(id))
                if (auto *body = store.GetActor(entry->actor).rigidbody)
                    bodies.push_back(body);
        return bodies;
    }
    SealSpatialQuery(domain);
    if (!domain.cpuScene)
        return {};
    auto bodies = JoltCpuQueries(*domain.cpuScene).QueryRigidbodiesInBounds(minimum, maximum, {layers, triggers});
    std::sort(bodies.begin(), bodies.end(),
              [](const auto *a, const auto *b) { return a->GetComponentID() < b->GetComponentID(); });
    return bodies;
}
bool PhysicsWorld::SphereCast(const glm::vec3 &center, float radius, const glm::vec3 &direction, float maximum,
                              RaycastHit &hit, uint32_t layers, bool triggers) const
{
    return QueryClosestCast(CurrentDomain(), PhysicsQuerySphere{center, radius}, direction, maximum, hit, layers,
                            triggers);
}
bool PhysicsWorld::BoxCast(const glm::vec3 &center, const glm::vec3 &halfExtents, const glm::vec3 &direction,
                           const glm::quat &rotation, float maximum, RaycastHit &hit, uint32_t layers,
                           bool triggers) const
{
    return QueryClosestCast(CurrentDomain(), PhysicsQueryBox{center, halfExtents, rotation}, direction, maximum, hit,
                            layers, triggers);
}
bool PhysicsWorld::SweepBox(const BoxCollider &box, const glm::vec3 &position, const glm::quat &rotation,
                            const glm::vec3 &displacement, RaycastHit &hit) const
{
    auto &domain = DomainForComponent(box);
    RequireOwnerThread();
    (void)Vector(position);
    (void)Rotation(rotation);
    (void)Vector(displacement);
    const double distance = std::hypot(double(displacement.x), double(displacement.y), double(displacement.z));
    hit = {};
    const auto *object = box.GetGameObject();
    if (!object || distance == 0)
        return false;
    if (distance > std::numeric_limits<float>::max())
        throw std::invalid_argument("BoxCollider sweep displacement exceeds device coordinates");
    if (!domain.UsesGpu()) {
        SealSpatialQuery(domain);
        return domain.cpuScene && JoltCpuQueries(*domain.cpuScene).SweepBox(box, position, rotation, displacement, hit);
    }
    const auto layers = TagLayerManager::Instance().GetLayerCollisionMask(object->GetLayer());
    const auto volume = CookBoxSweep(box, position, rotation, layers);
    return volume && RunGpuShapeCast(domain, *volume, displacement, static_cast<float>(distance), hit, &box);
}

bool PhysicsWorld::CapsuleCast(const glm::vec3 &a, const glm::vec3 &b, float radius, const glm::vec3 &direction,
                               float maximum, RaycastHit &hit, uint32_t layers, bool triggers) const
{
    return QueryClosestCast(CurrentDomain(), PhysicsQueryCapsule{a, b, radius}, direction, maximum, hit, layers,
                            triggers);
}

std::vector<PhysicsShapeState> PhysicsWorld::GetBodyShapeStates(uint32_t id, bool triggers) const
{
    RequireOwnerThread();
    auto &domain = DomainForBody(id);
    if (ReadBodyBackend(domain, id) == Backend::Cpu) {
        RunCpuControl(domain);
        return JoltCpuQueries(*domain.cpuScene).GatherBodyShapes(id, triggers);
    }

    const auto &publication = ReadInxPhyGpuQueryPublication(domain);
    const auto work =
        domain.nativeRuntime->PrepareBodyShapes(publication, publication.WorldRow(domain.owner.id), id, triggers);
    if (work.packet)
        RunPreparedWork(domain, work.packet);
    FrameWorkOwner::Scope materialize(*m_gpuWork);
    return work.ReadHostShapes();
}

std::vector<PhysicsBoxShapeState> PhysicsWorld::GetBodyBoxShapeStates(uint32_t id, bool triggers) const
{
    RequireOwnerThread();
    auto &domain = DomainForBody(id);
    if (ReadBodyBackend(domain, id) == Backend::Cpu) {
        RunCpuControl(domain);
        return JoltCpuQueries(*domain.cpuScene).GatherBodyBoxes(id, triggers);
    }
    std::vector<PhysicsBoxShapeState> result;
    for (const auto &state : GetBodyShapeStates(id, triggers))
        if (state.geometry->type == PhysicsShapeType::Box)
            result.push_back({state.memberIndex, state.center, state.rotation,
                              glm::vec3(state.geometry->dimensions) * .5f, state.friction, state.bounciness});
    return result;
}

std::shared_ptr<particle::GpuParticleCollisionDevicePayload> PhysicsWorld::PrepareParticleCollisionScene(
    Scene &scene, const std::shared_ptr<const particle::GpuParticleCollisionDevicePayload> &previous, uint64_t revision,
    const std::shared_ptr<const void> &consumer) const
{
    RequireOwnerThread();
    auto &domain = *scene.GetRuntimeWorld()->physics;
    if (!consumer)
        throw std::invalid_argument("GPU particle collision export requires a live consumer");
    if (!domain.UsesGpu())
        throw std::invalid_argument("Particle collision requires a GPU physics scene");
    using namespace physics::inxphygpu;
    (void)ReadInxPhyGpuQueryPublication(domain);
    const auto publication = domain.nativeFixedPublication;
    const auto *priorSource =
        static_cast<const InxPhyGpuFixedPublication *>(previous ? previous->sourcePublication.get() : nullptr);
    const bool matchesQuiescentSource =
        publication && priorSource &&
        (priorSource == publication.get() ||
         (publication->IsQuiescentSkipped() && publication->SharesBodyStates(*priorSource)));
    if (previous && previous->sourcePublicationStationary && matchesQuiescentSource) {
        domain.stickyParticleConsumer = consumer;
        domain.stickyParticleScene = &scene;
        domain.stickyParticleEpoch = domain.owner.simulation.simulationEpoch;
        domain.stickyParticleSteps = 512;
        domain.stickyParticleNextRevision = std::max(domain.stickyParticleNextRevision, revision);
        return std::const_pointer_cast<particle::GpuParticleCollisionDevicePayload>(previous);
    }
    const bool stationary = !previous || matchesQuiescentSource;
    domain.stickyParticleConsumer = consumer;
    domain.stickyParticleScene = &scene;
    domain.stickyParticleEpoch = domain.owner.simulation.simulationEpoch;
    domain.stickyParticleSteps = 512;
    domain.stickyParticleNextRevision = std::max(domain.stickyParticleNextRevision, revision + 1);
    const auto recordStickyReturn = [&](const std::shared_ptr<particle::GpuParticleCollisionDevicePayload> &returned) {
        if (previous && previous.get() != returned.get())
            domain.stickyParticlePreviousAlt = previous;
        else if (domain.stickyParticlePrevious && domain.stickyParticlePrevious.get() != returned.get())
            domain.stickyParticlePreviousAlt = domain.stickyParticlePrevious;
        domain.stickyParticlePrevious = returned;
        domain.stickyParticleNextRevision = std::max(domain.stickyParticleNextRevision, returned->revision + 1);
    };
    if (publication && publication->precomputedParticles && publication->precomputedParticles->scene == &scene) {
        const auto &pre = *publication->precomputedParticles;
        if (stationary && pre.stationary && pre.stationary->revision >= revision) {
            auto result = pre.stationary;
            result->sourcePublication = publication;
            result->sourcePublicationStationary = true;
            recordStickyReturn(result);
            return result;
        }
        if (!stationary && previous) {
            if (pre.movingFromPriorPub && pre.movingFromPriorPub->revision >= revision &&
                previous->sourcePublication.get() == pre.priorPublication &&
                previous->rows.size() == pre.movingFromPriorPub->rows.size() &&
                previous->topologyRevision == pre.movingFromPriorPub->topologyRevision) {
                auto result = pre.movingFromPriorPub;
                result->sourcePublication = publication;
                result->sourcePublicationStationary = false;
                recordStickyReturn(result);
                return result;
            }
            if (pre.movingFromSticky && pre.movingFromSticky->revision >= revision &&
                previous.get() == pre.stickyBase) {
                auto result = pre.movingFromSticky;
                result->sourcePublication = publication;
                result->sourcePublicationStationary = false;
                recordStickyReturn(result);
                return result;
            }
            if (pre.movingFromStickyAlt && pre.movingFromStickyAlt->revision >= revision &&
                previous.get() == pre.stickyBaseAlt) {
                auto result = pre.movingFromStickyAlt;
                result->sourcePublication = publication;
                result->sourcePublicationStationary = false;
                recordStickyReturn(result);
                return result;
            }
        }
    }
    std::shared_ptr<particle::GpuParticleCollisionDevicePayload> result;
    InxPhyGpuSceneRuntime::PublicationWork work;
    {
        FrameWorkOwner::Scope preparation(*m_gpuWork);
        work = domain.nativeRuntime->PrepareParticleCollision(*publication, publication->WorldRow(domain.owner.id),
                                                              &scene, previous, revision,
                                                              [&](auto payload) { result = std::move(payload); });
    }
    for (;;) {
        RunPreparedWork(domain, std::move(work.packet));
        FrameWorkOwner::Scope materialize(*m_gpuWork);
        if (work.seal)
            work.seal();
        if (!work.continueAfterReceipt)
            break;
        work = work.continueAfterReceipt(*publication);
        if (!work.packet && !work.seal && !work.continueAfterReceipt)
            break;
    }
    if (result) {
        result->sourcePublication = publication;
        result->sourcePublicationStationary = stationary;
        recordStickyReturn(result);
    }
    return result;
}

} // namespace infernux
