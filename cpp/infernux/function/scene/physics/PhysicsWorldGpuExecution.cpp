// SPDX-FileCopyrightText: 2026 Infernux contributors
// SPDX-License-Identifier: Apache-2.0
//
// InxPhyGPU topology preparation, multi-world fixed-step batch execution, device pose export
// binding, and live GPU actor/joint edit dispatch.

#include "PhysicsWorldInternal.h"

namespace infernux
{

void PhysicsWorld::AcceptInxPhyGpuGeometry(PhysicsDomain &domain)
{
    for (const auto &[id, revision] : domain.nativeTopologyActors) {
        const auto *entry = FindBodyRegistration(id);
        if (entry && entry->nativeAuthor && entry->stagedShapeRevision == revision) {
            const auto &accepted = entry->nativeAuthor->publication;
            accepted.AcceptGeometry(entry->actor, id, revision);
            accepted.ConsumeInitialVelocities(entry->actor, id);
        }
    }
    domain.nativeTopologyActors.clear();
}

bool PhysicsWorld::PollInxPhyGpuTopology(PhysicsDomain &domain, bool synchronous)
{
    const auto epoch = domain.owner.simulation.simulationEpoch;
    if (domain.nativeLayoutEpoch != epoch) {
        // The initial layout can be prepared after the first observation was
        // requested. Keep requests for this Play epoch across layout setup.
        auto motion = std::exchange(domain.nextFixedMotion, {});
        domain.RetireInxPhyGpuFixed();
        if (domain.nextFixedMotionEpoch == epoch)
            domain.nextFixedMotion = std::move(motion);
        domain.nativeTopology.reset();
        domain.nativeRuntime.reset();
        domain.nativeLayoutEpoch = epoch;
    }
    if (domain.nativeTopologyQueued) {
        if (!synchronous)
            return false;
        RemoveQueuedInxPhyGpuTopology(domain);
    }
    if (!domain.nativeTopology)
        return true;
    auto &batch = *domain.nativeTopology->batch;
    if (!AdvanceGpuSceneBatch(batch, synchronous))
        return false;
    if (domain.nativeRuntime && domain.nativeRuntime != batch.runtime)
        domain.nativeRuntime->WithdrawWorld(domain.owner.id);
    domain.nativeRuntime = batch.runtime;
    AcceptInxPhyGpuGeometry(domain);
    AcceptInxPhyGpuPublication(domain, batch.completed, true, {});
    --batch.admissions;
    domain.nativeTopology.reset();
    return true;
}

bool PhysicsWorld::StageInxPhyGpuSetup(PhysicsDomain &domain)
{
    auto setup = CaptureInxPhyGpuSceneSetup(domain);
    if (!setup) {
        RetryCapacityBodyCreations(domain);
        setup = CaptureInxPhyGpuSceneSetup(domain);
    }
    if (!setup)
        return false;
    domain.nativeTopologyActors.clear();
    for (const auto &body : setup->world.bodies)
        domain.nativeTopologyActors.emplace_back(body.bodyId, body.shapeRevision);
    domain.nativeSetup = std::move(setup);
    domain.nativeNeedsLayout = true;
    domain.nativeBodyLayoutDirty = false;
    domain.AcceptGpuJointEdits();
    RegisterDomain(domain);
    return true;
}

namespace
{
std::shared_ptr<physics::inxphygpu::InxPhyGpuSceneRuntime> CreateInxPhyGpuRuntime(
    FrameWorkOwner &work, rhi::ComputeHost &host, const physics::inxphygpu::InxPhyGpuSceneModel &model,
    std::vector<physics::inxphygpu::InxPhyGpuRegisteredWorld> worlds, PhysicsFixedInputs input, uint32_t substeps,
    const std::vector<const physics::inxphygpu::InxPhyGpuFixedPublication *> &predecessors = {})
{
    using namespace physics::inxphygpu;
    const auto &config = EngineConfig::Get();
    const uint64_t shapes = model.geometries.size();
    const bool largeWorldBatch = worlds.size() > 16;
    const uint64_t perShapeContacts = largeWorldBatch ? 8ull : 16ull;
    // physicsMaxContactConstraints bounds 4-point manifolds on CPU; scale point-contact capacity accordingly.
    const uint64_t maxPointContacts =
        std::max(uint64_t{64}, uint64_t{config.physicsMaxContactConstraints} * (largeWorldBatch ? 1ull : 4ull));
    const auto contacts = std::clamp(shapes * perShapeContacts, uint64_t{64}, maxPointContacts);
    const auto rows = contacts * 4 + model.jointBindings.size() * 6;
    if (rows > UINT32_MAX / 12)
        throw std::length_error("GPU physics scene exceeds constraint index range");
    const InxPhyGpuCollisionCapacity collision{static_cast<uint32_t>(std::max(contacts, shapes * 16)),
                                               static_cast<uint32_t>(contacts)};
    InxPhyGpuContactSolver solver{static_cast<uint32_t>(rows), static_cast<uint32_t>(rows * 12)};
    solver.minimumRestitutionSpeed = config.physicsMinVelocityForRestitution;
    solver.linearCastThreshold = config.physicsLinearCastThreshold;
    solver.maxPenetrationRecovery = config.physicsMaxPenetrationDistance;
    return std::make_shared<InxPhyGpuSceneRuntime>(
        work, host, PhysicsShaderTarget(host), model, std::move(worlds), input.duration,
        ModelVector{input.gravity.x, input.gravity.y, input.gravity.z}, collision, solver, 16, true, substeps,
        InxPhyGpuRayBatchLayout{}, predecessors);
}
} // namespace

void PhysicsWorld::LaunchInxPhyGpuTopologies(const std::vector<PhysicsDomain *> &domains, uint32_t substeps)
{
    using namespace physics::inxphygpu;
    const auto groups = GroupInxPhyGpuModels(domains, [](const auto &, const auto &) { return true; });
    for (const auto &members : groups) {
        auto batch = std::make_shared<PhysicsGpuSceneBatch>();
        batch->initialize = true;
        batch->admissions = members.size();
        for (auto *domain : members)
            domain->nativeTopology.emplace(PhysicsDomain::InxPhyGpuTopology{batch});
        try {
            if (!m_gpuHost || !m_gpuWork)
                throw std::runtime_error("GPU physics requires engine compute services");
            auto &first = *members.front();
            const PhysicsFixedInputs input{first.owner.simulation.fixedTimeStep, first.gravity};
            const auto model = first.nativeSetup->model;
            if (members.size() == 1 && first.nativeRuntime) {
                batch->runtime =
                    first.nativeRuntime->Rebuild(*first.nativeSetup, *first.nativeFixedPublication, input, substeps);
            } else {
                std::vector<InxPhyGpuRegisteredWorld> worlds;
                std::vector<const InxPhyGpuFixedPublication *> predecessors;
                worlds.reserve(members.size());
                predecessors.reserve(members.size());
                for (const auto *domain : members) {
                    worlds.push_back(domain->nativeSetup->world);
                    predecessors.push_back(domain->nativeFixedPublication.get());
                }
                batch->runtime = CreateInxPhyGpuRuntime(*m_gpuWork, *m_gpuHost, *model, std::move(worlds), input,
                                                        substeps, predecessors);
            }
            for (auto *domain : members) {
                domain->nativeSetup->model = model;
                domain->nativeNeedsLayout = false;
            }
            EnqueueGpuSceneBatch(batch);
        } catch (...) {
            batch->error = std::current_exception();
        }
    }
}

bool PhysicsWorld::HasQueuedInxPhyGpuWork() const noexcept
{
    return !m_pendingGpuTopologies.empty() || !m_pendingGpuEdits.empty() || !m_pendingGpuFixed.empty();
}

bool PhysicsWorld::DispatchQueuedInxPhyGpuWork()
{
    return DispatchInxPhyGpuTopologies() || DispatchQueuedInxPhyGpuEdits() || DispatchInxPhyGpuFixed(true);
}

bool PhysicsWorld::DispatchInxPhyGpuTopologies()
{
    auto pending = std::exchange(m_pendingGpuTopologies, {});
    if (pending.empty())
        return false;
    for (auto *domain : pending)
        domain->nativeTopologyQueued = false;
    std::sort(pending.begin(), pending.end(), [](auto *a, auto *b) { return a->owner.id < b->owner.id; });
    LaunchInxPhyGpuTopologies(pending, static_cast<uint32_t>(EngineConfig::Get().physicsCollisionSteps));
    return true;
}

void PhysicsWorld::RemoveQueuedInxPhyGpuTopology(PhysicsDomain &domain) noexcept
{
    if (!std::exchange(domain.nativeTopologyQueued, false))
        return;
    auto &pending = m_pendingGpuTopologies;
    pending.erase(std::remove(pending.begin(), pending.end(), &domain), pending.end());
}

bool PhysicsWorld::PrepareInxPhyGpuTopology(PhysicsDomain &domain, uint32_t substeps, bool synchronous)
{
    while (PollInxPhyGpuTopology(domain, synchronous)) {
        if (!NeedsInxPhyGpuTopology(domain, substeps))
            return true;
        if (!StageInxPhyGpuSetup(domain))
            return false;
        if (!synchronous && m_gpuWork && m_gpuWork->IsActive()) {
            m_pendingGpuTopologies.push_back(&domain);
            domain.nativeTopologyQueued = true;
            return false;
        }
        LaunchInxPhyGpuTopologies({&domain}, substeps);
    }
    return false;
}

std::shared_ptr<PhysicsGpuRenderJob> PhysicsWorld::CaptureGpuRenderJob(PhysicsDomain &domain,
                                                                       bool numericalChange) const
{
    if (!m_exportGpuRenderPoses)
        return {};
    const WorldExecutionScope ownerScope(&domain.owner);
    FrameWorkOwner::Scope preparation(*m_gpuWork);
    auto &rendering = domain.rendering;
    const auto keys = CaptureRenderKeys();
    const auto generation =
        domain.queryGeneration.load(std::memory_order_acquire) + static_cast<uint64_t>(numericalChange);
    if (rendering.ready && rendering.ready->numericalGeneration == generation && rendering.ready->keys == keys) {
        return {};
    }
    const bool reuseAccepted = rendering.acceptedKeys == keys && RenderAuthorsCommitted(domain);
    auto snapshot = rendering.bindings.Capture(domain.owner, domain.bodyIdentityRevision, reuseAccepted);
    if (!snapshot || !rendering.bindings.NeedsExport(*snapshot, generation))
        return {};
    auto job = std::make_shared<PhysicsGpuRenderJob>();
    job->snapshot = std::move(snapshot);
    job->keys = keys;
    job->bodyIdentityRevision = domain.bodyIdentityRevision;
    return job;
}

std::shared_ptr<const PhysicsFixedMotionRows> PhysicsWorld::CaptureGpuViewMotion() const
{
    const auto &manager = SceneManager::Instance();
    if (!manager.m_runtimeFramePublication)
        return {};
    std::vector<Transform *> requested;
    manager.CollectPresentationViewTransforms(requested);
    const auto dependencies = CollectCpuPoseReads(requested, true);
    if (dependencies.empty())
        return {};
    std::vector<uint32_t> bodies;
    bodies.reserve(dependencies.size());
    for (const auto &dependency : dependencies)
        bodies.push_back(dependency.second->GetBodyId());
    std::sort(bodies.begin(), bodies.end());
    return std::make_shared<PhysicsFixedMotionRows>(PhysicsFixedMotionRows{std::move(bodies), PresentationPoseFields});
}

PhysicsGpuRenderPoses &PhysicsWorld::EnsureGpuRenderPoses()
{
    if (!m_gpuRenderProgram)
        m_gpuRenderProgram = std::make_unique<PhysicsGpuRenderPoses>(
            *m_gpuHost, physics::inxphygpu::LoadInxPhyGpuProgram("render_poses", PhysicsShaderTarget(*m_gpuHost)));
    return *m_gpuRenderProgram;
}

namespace
{
using GpuSceneRuntime = physics::inxphygpu::InxPhyGpuSceneRuntime;
using GpuFixedPublication = physics::inxphygpu::InxPhyGpuFixedPublication;

struct PhysicsGpuRenderConsumer
{
    PhysicsDomain *domain;
    std::weak_ptr<PhysicsGpuRenderJob> job;
    ContactStreamIdentity identity;
};

GpuSceneRuntime::FixedOutput PrepareInxPhyGpuRender(const physics::inxphygpu::InxPhyGpuBodyPoseRows &poses,
                                                    const std::vector<PhysicsGpuRenderConsumer> &consumers,
                                                    const PhysicsGpuRenderPoses &program)
{
    std::vector<std::shared_ptr<PhysicsGpuRenderJob>> jobs;
    std::vector<PhysicsGpuRenderBindings::Export *> exports;
    jobs.reserve(consumers.size());
    exports.reserve(consumers.size());
    for (const auto &consumer : consumers) {
        auto job = consumer.job.lock();
        if (!job)
            continue;
        const WorldExecutionScope scope(&consumer.domain->owner);
        job->output = consumer.domain->rendering.bindings.PrepareExport(
            job->snapshot, poses.layout, [&](PhysicsActorHandle actor, uint32_t body) {
                return poses.FindBody(consumer.identity.worldId, actor, body);
            });
        exports.push_back(&*job->output);
        jobs.push_back(std::move(job));
    }
    auto batch = PhysicsGpuRenderBindings::PrepareDeviceExports(poses.source, exports, program);
    if (!batch.output)
        return {};
    return {std::move(batch.uploads), std::move(batch.dispatches),
            [jobs = std::move(jobs), exports = std::move(exports), output = std::move(batch.output)] {
                PhysicsGpuRenderBindings::SealDeviceExports(exports, *output);
            }};
}

} // namespace

void PhysicsWorld::AcceptInxPhyGpuPublication(
    PhysicsDomain &domain, std::shared_ptr<const physics::inxphygpu::InxPhyGpuFixedPublication> publication,
    bool numericalChange, const std::shared_ptr<PhysicsGpuRenderJob> &job)
{
    if (publication)
        domain.nativeFixedPublication = std::move(publication);
    if (numericalChange) {
        domain.queryGeneration.fetch_add(1, std::memory_order_release);
        domain.requestedMotion.clear();
    }
    if (job && job->output) {
        job->numericalGeneration = domain.queryGeneration.load(std::memory_order_acquire);
        domain.rendering.ready = job;
    }
}

void PhysicsDomain::BeginInxPhyGpuFixed(ContactStreamIdentity identity, PhysicsFixedInputs input)
{
    auto &physics = PhysicsWorld::Instance();
    physics.RequireOwnerThread();
    physics.RequireHealthyStep(*this);
    if (!nativeSetup || retiring || nativeEdit || nativeFixedAdmission || gpuJointLayoutDirty ||
        identity.worldId != owner.id || identity.simulationEpoch != owner.simulation.simulationEpoch)
        throw std::logic_error("inxphygpu fixed admission requires its live scene layout and fixed identity");
    auto policy = physics.CaptureContactPolicy(*this);
    auto edits = CaptureGpuJointEdits();
    const auto fixedTicks =
        !policy.Requested() && participants.empty() && nextFixedMotion.empty() ? requestedFixedTicks : 1u;
    auto motion = std::exchange(nextFixedMotion, {});
    // A view consumes the final accepted pose of the frame. It can share the
    // final output of a resident window without adding a per-tick barrier.
    if (auto views = physics.CaptureGpuViewMotion())
        motion.push_back(std::move(views));
    const bool canQuiescentSkip = nativeRuntime && !nativeNeedsLayout && gpuBodyCommands.empty() && edits.empty() &&
                                  !policy.Requested() && participants.empty() && motion.empty() &&
                                  nativeRuntime->CanSkipQuiescentFixed(identity, input);
    auto job = physics.CaptureGpuRenderJob(*this, !canQuiescentSkip);
    const bool numericalChange = !canQuiescentSkip || static_cast<bool>(job);
    nativeFixedAdmission.emplace(InxPhyGpuFixedAdmission{identity,
                                                         input,
                                                         std::move(policy),
                                                         std::move(job),
                                                         std::exchange(gpuBodyCommands, {}),
                                                         std::move(edits),
                                                         participants,
                                                         {},
                                                         fixedTicks,
                                                         std::move(motion),
                                                         0,
                                                         numericalChange});
    physics.m_pendingGpuFixed.push_back(this);
    gpuTargetAuthors.reset();
    AcceptGpuJointEdits();
}

void PhysicsWorld::EnqueueGpuSceneBatch(const std::shared_ptr<PhysicsGpuSceneBatch> &batch)
{
    auto &running = m_runningGpuBatches;
    const auto previous = std::find_if(running.rbegin(), running.rend(), [&](const auto &entry) {
        return entry->InFlight() && entry->runtime == batch->runtime;
    });
    if (previous != running.rend())
        batch->predecessor = *previous;
    running.erase(std::remove_if(running.begin(), running.end(), [](const auto &entry) { return !entry->InFlight(); }),
                  running.end());
    running.push_back(batch);
}

bool PhysicsWorld::HasReadyInxPhyGpuBatch()
{
    auto &running = m_runningGpuBatches;
    running.erase(std::remove_if(running.begin(), running.end(), [](const auto &batch) { return !batch->InFlight(); }),
                  running.end());
    return std::any_of(running.begin(), running.end(), [](const auto &batch) { return batch->Ready(); });
}

void PhysicsWorld::ServiceAdmittedGpuBatches()
{
    for (const auto &batch : m_runningGpuBatches) {
        if (!batch->HasExecutionTurn())
            continue;
        // When servicing required world frames, start and submit newly queued fixed
        // batches immediately instead of deferring their GPU submission to late background work.
        if (!batch->initialize && batch->begin && batch->Ready() && m_gpuWork && m_gpuWork->IsRequiredService()) {
            try {
                (void)AdvanceGpuSceneBatch(*batch, false);
            } catch (...) {
                batch->error = std::current_exception();
            }
            continue;
        }
        if ((!batch->initialize && batch->begin) || batch->Ready())
            continue;
        try {
            AdvanceInxPhyGpuSource(*batch->runtime, false);
        } catch (...) {
            // The admitting World reports the failure at its boundary.
            batch->error = std::current_exception();
        }
    }
}

bool PhysicsWorld::WaitForSubmittedFixedBatch(uint64_t timeoutNanoseconds)
{
    for (const auto &batch : m_runningGpuBatches) {
        if (batch->initialize || batch->begin || !batch->admissions || !batch->HasExecutionTurn())
            continue;
        const auto result = batch->runtime->WaitForSubmittedReceipt(timeoutNanoseconds);
        if (result != FrameWorkWaitResult::Blocked)
            return result == FrameWorkWaitResult::Progress;
    }
    return false;
}

PhysicsWorld::GpuSceneBatchProgress PhysicsWorld::AdvanceReadyInxPhyGpuBatch()
{
    for (auto entry = m_runningGpuBatches.begin(); entry != m_runningGpuBatches.end();) {
        const auto batch = *entry;
        if (!batch->InFlight()) {
            entry = m_runningGpuBatches.erase(entry);
            continue;
        }
        if (!batch->Ready()) {
            ++entry;
            continue;
        }
        try {
            (void)AdvanceGpuSceneBatch(*batch, false);
        } catch (...) {
            // The admitting World reports the failure at its boundary.
        }
        return batch->InFlight() ? GpuSceneBatchProgress::Advanced : GpuSceneBatchProgress::Settled;
    }
    return GpuSceneBatchProgress::None;
}

bool PhysicsWorld::DispatchInxPhyGpuFixed(bool collectPausedGroup)
{
    using namespace physics::inxphygpu;
    auto pending = std::exchange(m_pendingGpuFixed, {});
    if (pending.empty())
        return false;
    std::sort(pending.begin(), pending.end(), [](auto *a, auto *b) { return a->owner.id < b->owner.id; });
    const auto groups = GroupInxPhyGpuModels(
        pending, [](const auto &world, const auto &first) { return world.admittedSubsteps == first.admittedSubsteps; });
    const bool pausedGroup = collectPausedGroup && SceneManager::Instance().NeedsPausedStepObservation();
    bool dispatched = false;
    for (const auto &members : groups) {
        const auto &first = *members.front();
        if (pausedGroup && first.owner.simulation.pausedStepPending &&
            std::any_of(m_domains.begin(), m_domains.end(), [&](const auto *peer) {
                if (peer->nativeFixedAdmission || !peer->owner.simulation.pausedStepPending)
                    return false;
                const auto *predecessor = peer->nativeTopology ? peer->nativeTopology->batch.get()
                                          : peer->nativeEdit   ? peer->nativeEdit->batch.get()
                                                               : nullptr;
                if (!predecessor || predecessor->error)
                    return false;
                const auto &model = peer->nativeSetup->model;
                const auto &admitted = first.nativeSetup->model;
                return model == admitted || model->Matches(*admitted);
            })) {
            // Let an admitted GPU predecessor of the paused group settle before
            // sealing Fixed. All members can then hand off into one layout.
            m_pendingGpuFixed.insert(m_pendingGpuFixed.end(), members.begin(), members.end());
            continue;
        }
        dispatched = true;
        auto batch = std::make_shared<PhysicsGpuSceneBatch>();
        batch->admissions = members.size();
        for (auto *domain : members)
            domain->nativeFixedAdmission->batch = batch;
        try {
            const auto substeps = members.front()->admittedSubsteps;
            auto model = members.front()->nativeSetup->model;
            auto runtime = members.front()->nativeRuntime;
            std::vector<GpuSceneRuntime::FixedMember> fixedMembers;
            fixedMembers.reserve(members.size());
            for (const auto *domain : members) {
                const auto &admission = *domain->nativeFixedAdmission;
                fixedMembers.push_back({admission.identity, admission.input});
            }
            const bool reuse = runtime &&
                               std::all_of(members.begin(), members.end(),
                                           [&](const auto *domain) {
                                               return runtime == domain->nativeRuntime && !domain->nativeNeedsLayout;
                                           }) &&
                               runtime->ResolveReusableFixedMembers(fixedMembers, substeps);
            if (!reuse) {
                std::vector<InxPhyGpuRegisteredWorld> worlds;
                std::vector<const GpuFixedPublication *> predecessors;
                worlds.reserve(members.size());
                predecessors.reserve(members.size());
                for (const auto *domain : members) {
                    worlds.push_back(domain->nativeSetup->world);
                    predecessors.push_back(domain->nativeFixedPublication.get());
                }
                const auto input = members.front()->nativeFixedAdmission->input;
                if (members.size() == 1 && runtime)
                    runtime = runtime->Rebuild(*members.front()->nativeSetup, *predecessors.front(), input, substeps);
                else
                    runtime = CreateInxPhyGpuRuntime(*m_gpuWork, *m_gpuHost, *model, std::move(worlds), input, substeps,
                                                     predecessors);
                for (auto &member : fixedMembers)
                    member.row = runtime->EnrolledRow(member.identity.worldId);
                batch->initialize = true;
            }

            bool reports = false;
            uint32_t fixedTicks = members.front()->nativeFixedAdmission->fixedTicks;
            float fixedDuration = members.front()->nativeFixedAdmission->input.duration;
            for (const auto *domain : members) {
                fixedTicks = std::min(fixedTicks, domain->nativeFixedAdmission->fixedTicks);
                fixedDuration = std::min(fixedDuration, domain->nativeFixedAdmission->input.duration);
            }
            const bool allPausedExplicitStep = std::all_of(members.begin(), members.end(), [](const auto *domain) {
                return domain->owner.simulation.isPaused && domain->owner.simulation.pausedStepPending;
            });
            fixedTicks = reuse ? (allPausedExplicitStep ? fixedTicks
                                                        : runtime->ResidentFixedTickLimit(fixedTicks, fixedDuration))
                               : 1;
            std::vector<PhysicsSceneBodyCommand> commands;
            std::vector<InxPhyGpuSceneJointUpdate> edits;
            std::vector<InxPhyGpuSceneParticipants> participants;
            std::vector<PhysicsGpuRenderConsumer> consumers;
            std::vector<GpuSceneRuntime::FixedMotionRequest> motion;
            for (size_t member = 0; member < members.size(); ++member) {
                auto *domain = members[member];
                auto &admission = *domain->nativeFixedAdmission;
                auto &fixed = fixedMembers[member];
                admission.batchRow = fixed.row;
                admission.fixedTicks = fixedTicks;
                admission.identity.fixedStepIndex += fixedTicks - 1;
                fixed.identity = admission.identity;
                reports |= admission.contacts.Requested();
                commands.insert(commands.end(), std::make_move_iterator(admission.commands.begin()),
                                std::make_move_iterator(admission.commands.end()));
                edits.insert(edits.end(), std::make_move_iterator(admission.jointEdits.begin()),
                             std::make_move_iterator(admission.jointEdits.end()));
                if (!admission.participants.empty())
                    participants.push_back({domain->owner.id, std::move(admission.participants)});
                if (admission.renderJob)
                    consumers.push_back({domain, admission.renderJob, admission.identity});
                if (!admission.motion.empty())
                    motion.push_back({domain->owner.id, std::move(admission.motion)});
                domain->nativeSetup->model = model;
                if (domain->nativeRuntime && domain->nativeRuntime != runtime)
                    domain->nativeRuntime->WithdrawWorld(domain->owner.id);
                domain->nativeRuntime = runtime;
                domain->nativeNeedsLayout = false;
            }
            GpuSceneRuntime::FixedOutputPreparation prepareOutput;
            if (!consumers.empty() || !motion.empty())
                prepareOutput = [this, runtime = runtime.get(), consumers = std::move(consumers),
                                 motion = std::move(motion)](const auto &poses) mutable {
                    auto &program = EnsureGpuRenderPoses();
                    auto output = consumers.empty() ? GpuSceneRuntime::FixedOutput{}
                                                    : PrepareInxPhyGpuRender(poses, consumers, program);
                    if (!motion.empty())
                        runtime->AppendFixedMotion(output, poses, std::move(motion), program);
                    return output;
                };
            batch->runtime = runtime;
            batch->begin = [runtime = runtime.get(), reports, fixedTicks, fixedMembers = std::move(fixedMembers),
                            commands = std::move(commands), edits = std::move(edits),
                            prepareOutput = std::move(prepareOutput),
                            participants = std::move(participants)]() mutable {
                runtime->BeginFixed(fixedMembers, commands, false, reports, edits, std::move(prepareOutput), {},
                                    participants, fixedTicks);
            };
            EnqueueGpuSceneBatch(batch);
        } catch (...) {
            batch->error = std::current_exception();
        }
    }
    return dispatched;
}

bool PhysicsDomain::PublishInxPhyGpuFixed()
{
    PhysicsWorld::Instance().RequireOwnerThread();
    const auto &admission = nativeFixedAdmission.value();
    const auto &completed = admission.batch->completed;
    if (!completed)
        return false;
    const auto &result = completed->worlds.at(admission.batchRow);
    const auto &id = admission.identity;
    if (result.identity.worldId != id.worldId || result.identity.simulationEpoch != id.simulationEpoch ||
        result.attemptedFixedStepIndex != id.fixedStepIndex ||
        (result.status == 0 && result.identity.fixedStepIndex != id.fixedStepIndex))
        throw std::runtime_error("inxphygpu did not complete the admitted scene fixed step");
    completedFixedTicks = result.completedTicks;
    if (result.status != 0) {
        if ((result.status & physics::inxphygpu::SceneCcdImpactCapacityExceeded) != 0)
            throw std::runtime_error("inxphygpu CCD exceeded the scene impact capacity");
        if ((result.status & physics::inxphygpu::SceneCcdUnresolvedSweep) != 0)
            throw std::runtime_error("inxphygpu CCD sweep did not converge");
        const auto firstRejected = id.fixedStepIndex - admission.fixedTicks + 1 + completedFixedTicks;
        throw std::runtime_error("inxphygpu rejected fixed step " + std::to_string(firstRejected) + " for world " +
                                 std::to_string(id.worldId) + " with device status " + std::to_string(result.status));
    }
    completed->PublishContacts(admission.batchRow, contacts, admission.contacts);
    auto &physics = PhysicsWorld::Instance();
    physics.AcceptInxPhyGpuGeometry(*this);
    physics.AcceptInxPhyGpuPublication(*this, completed, admission.numericalChange, admission.renderJob);
    --admission.batch->admissions;
    nativeFixedAdmission.reset();
    return true;
}

void PhysicsDomain::RetireInxPhyGpuFixed() noexcept
{
    PhysicsWorld::Instance().RemoveQueuedInxPhyGpuTopology(*this);
    if (nativeFixedAdmission && !nativeFixedAdmission->batch) {
        auto &pending = PhysicsWorld::Instance().m_pendingGpuFixed;
        pending.erase(std::remove(pending.begin(), pending.end(), this), pending.end());
    }
    if (nativeFixedAdmission && nativeFixedAdmission->batch)
        --nativeFixedAdmission->batch->admissions;
    if (nativeEdit) {
        if (nativeEdit->batch) {
            --nativeEdit->batch->admissions;
        } else {
            auto &pending = PhysicsWorld::Instance().m_pendingGpuEdits;
            pending.erase(std::remove_if(pending.begin(), pending.end(),
                                         [this](const auto &edit) { return edit.domain == this; }),
                          pending.end());
        }
    }
    nativeFixedAdmission.reset();
    nextFixedMotion.clear();
    if (nativeTopology && std::exchange(nativeTopology->enrolled, false)) {
        auto &batch = *nativeTopology->batch;
        --batch.admissions;
        if (batch.runtime) {
            batch.runtime->WithdrawWorld(owner.id);
            if (!batch.admissions && !batch.completed)
                batch.runtime->Retire();
        }
    }
    if (nativeRuntime) {
        nativeRuntime->WithdrawWorld(owner.id);
        if (nativeRuntime.use_count() == 1)
            nativeRuntime->Retire();
    }
    nativeEdit.reset();
    nativeSetup.reset();
    nativeNeedsLayout = true;
    nativeFixedPublication.reset();
    nativeTopologyActors.clear();
}

void PhysicsDomain::RequestInxPhyGpuAuthorPresentation() const
{
    if (UsesGpu() && owner.simulation.isPaused && !retiring) {
        const WorldExecutionScope scope(&owner);
        SceneManager::Instance().RequestPausedAuthorPresentation();
    }
}

void PhysicsDomain::MarkInxPhyGpuTopology() noexcept
{
    if (UsesGpu()) {
        nativeBodyLayoutDirty = true;
        RequestInxPhyGpuAuthorPresentation();
    }
}

void PhysicsWorld::AdvanceInxPhyGpuSource(physics::inxphygpu::InxPhyGpuSceneRuntime &runtime, bool synchronous) const
{
    if (synchronous) {
        m_gpuWork->DrainRequired(
            runtime.SourceId(), [] { return FrameGpuAvailability::Ready; },
            [&](auto, auto timeout) { return runtime.WaitForProgress(timeout); });
    } else if (m_gpuWork->IsActive()) {
        const bool requiredService = m_gpuWork->IsRequiredService();
        const auto availability = [this, requiredService] {
            return requiredService ? FrameGpuAvailability::Ready : Availability(*m_gpuHost);
        };
        (void)m_gpuWork->AdvanceDependency(runtime.SourceId(), availability);
    }
}

bool PhysicsWorld::AdvanceInxPhyGpuEdit(PhysicsDomain &domain, bool synchronous)
{
    if (!domain.nativeEdit)
        return true;
    if (!domain.nativeEdit->batch) {
        if (!synchronous)
            return false;
        DispatchQueuedInxPhyGpuEdits();
    }
    const auto &edit = *domain.nativeEdit;
    auto &batch = *edit.batch;
    if (!AdvanceGpuSceneBatch(batch, synchronous))
        return false;
    AcceptInxPhyGpuPublication(domain, batch.completed, edit.numericalChange, edit.renderJob);
    --batch.admissions;
    domain.nativeEdit.reset();
    return true;
}

void PhysicsWorld::CollectInxPhyGpuEdit(PhysicsDomain &domain, std::vector<PhysicsGpuSceneEdit> &pending)
{
    auto joints = domain.CaptureGpuJointEdits();
    const bool numerical = !domain.gpuBodyCommands.empty() || !joints.empty();
    auto render = CaptureGpuRenderJob(domain, numerical);
    if (numerical || render) {
        auto &request = pending.emplace_back(PhysicsGpuSceneEdit{&domain, {}, std::move(joints), std::move(render)});
        request.commands.swap(domain.gpuBodyCommands);
        domain.gpuTargetAuthors.reset();
        domain.AcceptGpuJointEdits();
    }
}

bool PhysicsWorld::DispatchQueuedInxPhyGpuEdits()
{
    auto pending = std::exchange(m_pendingGpuEdits, {});
    if (pending.empty())
        return false;
    DispatchInxPhyGpuEdits(std::move(pending));
    return true;
}

void PhysicsWorld::DispatchInxPhyGpuEdits(std::vector<PhysicsGpuSceneEdit> pending)
{
    using namespace physics::inxphygpu;
    struct EditGroup
    {
        std::shared_ptr<PhysicsGpuSceneBatch> batch;
        std::vector<PhysicsSceneBodyCommand> commands;
        std::vector<InxPhyGpuSceneJointUpdate> joints;
        std::vector<PhysicsGpuRenderConsumer> consumers;
    };
    std::vector<EditGroup> groups;
    std::unordered_map<GpuSceneRuntime *, size_t> byRuntime;
    for (auto &request : pending) {
        auto &domain = *request.domain;
        auto &runtime = domain.nativeRuntime;
        const auto [index, inserted] = byRuntime.try_emplace(runtime.get(), groups.size());
        if (inserted) {
            auto batch = std::make_shared<PhysicsGpuSceneBatch>();
            batch->runtime = runtime;
            groups.push_back({std::move(batch), {}, {}, {}});
        }
        auto &group = groups[index->second];
        const bool numerical = !request.commands.empty() || !request.joints.empty();
        if (request.render) {
            const auto identity = domain.nativeFixedPublication->WorldState(domain.owner.id).identity;
            group.consumers.push_back({&domain, request.render, identity});
        }
        group.commands.insert(group.commands.end(), std::make_move_iterator(request.commands.begin()),
                              std::make_move_iterator(request.commands.end()));
        group.joints.insert(group.joints.end(), std::make_move_iterator(request.joints.begin()),
                            std::make_move_iterator(request.joints.end()));
        domain.nativeEdit.emplace(PhysicsDomain::InxPhyGpuEdit{group.batch, std::move(request.render), numerical});
        ++group.batch->admissions;
    }
    for (auto &group : groups) {
        GpuSceneRuntime::PublicationConsumer render;
        if (!group.consumers.empty()) {
            render = [this, consumers = std::move(group.consumers)](const GpuFixedPublication &publication) {
                auto output = PrepareInxPhyGpuRender(publication.RenderPoseRows(), consumers, EnsureGpuRenderPoses());
                if (output.dispatches.empty())
                    return GpuSceneRuntime::PublicationWork{};
                return GpuSceneRuntime::PublicationWork{
                    rhi::PrepareComputeBatch(*m_gpuHost, std::move(output.uploads), std::move(output.dispatches)),
                    std::move(output.seal)};
            };
        }
        auto &batch = *group.batch;
        batch.begin = [runtime = batch.runtime.get(), commands = std::move(group.commands),
                       joints = std::move(group.joints), render = std::move(render)]() mutable {
            runtime->BeginEdits(commands, joints, std::move(render));
        };
        EnqueueGpuSceneBatch(group.batch);
    }
}

bool PhysicsWorld::ServiceInxPhyGpuEdits(PhysicsDomain &domain)
{
    if (!AdvanceInxPhyGpuEdit(domain, false))
        return false;
    const auto count = EngineConfig::Get().physicsCollisionSteps;
    if (count <= 0)
        throw std::invalid_argument("Physics substeps must be positive");
    if (!EnsureStaticBoundaries(domain) || !PrepareInxPhyGpuTopology(domain, static_cast<uint32_t>(count), false))
        return false;
    const auto size = m_pendingGpuEdits.size();
    CollectInxPhyGpuEdit(domain, m_pendingGpuEdits);
    if (m_pendingGpuEdits.size() == size)
        return true;
    // The runtime owner visits the sibling worlds before dispatching the
    // shared edit packet, just as it does for topology and Fixed.
    domain.nativeEdit.emplace();
    if (m_gpuWork->IsActive())
        return false;
    DispatchQueuedInxPhyGpuEdits();
    return AdvanceInxPhyGpuEdit(domain, false);
}

void PhysicsWorld::CompleteDomainStep(PhysicsDomain &domain)
{
    RequireOwnerThread();
    RequireHealthyStep(domain);
    if (domain.stepPending && !domain.stepCompleted && !AdvanceFixedStep(domain, true)) {
        FailStep(domain);
        throw std::runtime_error("Synchronous physics read could not complete its admitted step");
    }
}

bool PhysicsWorld::AdvanceGpuJob(PhysicsDomain &domain, bool synchronous)
{
    auto &admission = *domain.nativeFixedAdmission;
    const bool ownerDrivesBatch = m_gpuWork->IsActive() && !synchronous;
    if (!admission.batch && !ownerDrivesBatch)
        DispatchInxPhyGpuFixed(false);
    if (!admission.batch)
        return false;
    auto &batch = *admission.batch;
    if (batch.error)
        std::rethrow_exception(batch.error);
    if (ownerDrivesBatch || batch.completed)
        return static_cast<bool>(batch.completed);
    return AdvanceGpuSceneBatch(batch, synchronous);
}

bool PhysicsWorld::AdvanceGpuSceneBatch(PhysicsGpuSceneBatch &batch, bool synchronous)
{
    if (batch.error)
        std::rethrow_exception(batch.error);
    if (batch.completed)
        return true;
    auto &runtime = *batch.runtime;
    try {
        if (batch.predecessor && batch.predecessor->InFlight() &&
            (!synchronous || !AdvanceGpuSceneBatch(*batch.predecessor, true)))
            return false;
        batch.predecessor.reset();
        if (runtime.IsRetiring())
            throw std::runtime_error("inxphygpu scene batch lost its execution state");
        if (batch.initialize) {
            auto initial = runtime.TakeInitial();
            if (!initial && synchronous) {
                AdvanceInxPhyGpuSource(runtime, synchronous);
                initial = runtime.TakeInitial();
            }
            if (!initial)
                return false;
            batch.initialize = false;
            if (!batch.begin) {
                batch.completed = std::make_shared<GpuFixedPublication>(std::move(*initial));
                return true;
            }
        }
        if (batch.begin) {
            std::exchange(batch.begin, {})();
            if (!synchronous && m_gpuWork->IsRequiredService())
                AdvanceInxPhyGpuSource(runtime, false);
        }
        auto completed = runtime.TakePublication();
        if (!completed && synchronous) {
            AdvanceInxPhyGpuSource(runtime, synchronous);
            completed = runtime.TakePublication();
        }
        if (completed) {
            batch.completed = std::make_shared<GpuFixedPublication>(std::move(*completed));
            // An idle World can keep referencing the newest batch allocation
            // at its unchanged fixed identity. Existing query leases stay valid.
            if (batch.completed->HasUnadvancedWorlds())
                for (const auto &state : batch.completed->worlds) {
                    if (state.status != 0 || state.completedTicks != 0)
                        continue;
                    const auto *world = SceneManager::Instance().FindRuntimeWorld(state.identity.worldId);
                    if (!world || !world->physics)
                        continue;
                    auto &domain = *world->physics;
                    const auto &previous = domain.nativeFixedPublication;
                    if (domain.nativeRuntime == batch.runtime && previous && !domain.nativeEdit &&
                        !domain.nativeFixedAdmission && domain.fixedGpuPhase != PhysicsDomain::FixedGpuPhase::Failed &&
                        !domain.presentationPoseReads && previous->FindAcceptedWorld(state.identity) &&
                        !previous->ObservedMotion(state.identity.worldId))
                        domain.nativeFixedPublication = batch.completed;
                }
        }
    } catch (...) {
        batch.error = std::current_exception();
        throw;
    }
    return static_cast<bool>(batch.completed);
}

} // namespace infernux
