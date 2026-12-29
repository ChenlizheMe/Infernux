// SPDX-FileCopyrightText: 2026 Infernux contributors
// SPDX-License-Identifier: Apache-2.0
//
// InxPhyGPU topology preparation, multi-world fixed-step batch execution, device pose export
// binding, and live GPU actor/joint edit dispatch.

#include "../ArticulationBody.h"
#include "PhysicsWorldInternal.h"
#include <core/threading/JobSystem.h>

namespace infernux
{
namespace
{
void WithdrawCandidate(PhysicsGpuSceneBatch &batch, uint64_t worldId, const GpuSceneRuntime *accepted) noexcept
{
    --batch.admissions;
    if (batch.runtime && batch.runtime.get() != accepted) {
        batch.runtime->WithdrawWorld(worldId);
        if (!batch.admissions && !batch.completed)
            batch.runtime->Retire();
    }
}
} // namespace

void PhysicsWorld::AcceptInxPhyGpuLayout(PhysicsDomain &domain, const PhysicsGpuSceneBatch &batch)
{
    if (domain.nativeRuntime != batch.runtime) {
        if (domain.nativeRuntime)
            domain.nativeRuntime->WithdrawWorld(domain.owner.id);
        domain.nativeRuntime = batch.runtime;
    }
    if (domain.proposedSetup) {
        domain.nativeSetup = std::move(domain.proposedSetup);
        for (const auto &body : domain.nativeSetup->world.bodies) {
            const auto *entry = FindBodyRegistration(body.bodyId);
            if (entry && entry->nativeAuthor && entry->stagedShapeRevision == body.shapeRevision) {
                const auto &accepted = entry->nativeAuthor->publication;
                accepted.AcceptGeometry(entry->actor, body.bodyId, body.shapeRevision);
                accepted.ConsumeInitialVelocities(entry->actor, body.bodyId);
            }
        }
    }
    // Deduplicate identical author models, but retain this world's full
    // physical parameters when sharing a topology with a different model.
    if (domain.nativeSetup->model != batch.model && domain.nativeSetup->model->Matches(*batch.model)) {
        domain.nativeSetup->model = batch.model;
        domain.nativeSetup->world.model = batch.model;
    }
    domain.nativeNeedsLayout = false;
    batch.runtime->AcceptTopology(domain.owner.id);
}

bool PhysicsWorld::PollInxPhyGpuTopology(PhysicsDomain &domain, bool synchronous)
{
    const auto epoch = domain.owner.simulation.simulationEpoch;
    if (domain.nativeLayoutEpoch != epoch) {
        // The first layout may be prepared after this Play's commands and reads were queued.
        auto commands = std::exchange(domain.gpuBodyCommands, {});
        auto impulses = std::exchange(domain.gpuImpulseBatches, {});
        auto motion = std::exchange(domain.nextFixedMotion, {});
        domain.RetireInxPhyGpuFixed();
        domain.gpuBodyCommands = std::move(commands);
        domain.gpuImpulseBatches = std::move(impulses);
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
    if (!AdvanceInxPhyGpuTopologyCandidate(domain, synchronous))
        return false;
    AcceptInxPhyGpuTopologyCandidate(domain);
    return true;
}

bool PhysicsWorld::AdvanceInxPhyGpuTopologyCandidate(PhysicsDomain &domain, bool synchronous)
{
    auto &batch = *domain.nativeTopology->batch;
    try {
        return AdvanceGpuSceneBatch(batch, synchronous);
    } catch (...) {
        // Only this admission owns the failed proposal. Keep the accepted
        // runtime and publication available as the next proposal's predecessor.
        DiscardInxPhyGpuTopologyCandidate(domain);
        throw;
    }
}

void PhysicsDomain::InxPhyGpuTopology::Withdraw(PhysicsDomain &domain) noexcept
{
    if (std::exchange(enrolled, false))
        WithdrawCandidate(*batch, domain.owner.id, domain.nativeRuntime.get());
}

void PhysicsWorld::DiscardInxPhyGpuTopologyCandidate(PhysicsDomain &domain) noexcept
{
    RemoveQueuedInxPhyGpuTopology(domain);
    if (auto candidate = std::exchange(domain.nativeTopology, std::nullopt))
        candidate->Withdraw(domain);
    domain.proposedSetup.reset();
    domain.nativeNeedsLayout = true;
    domain.publishTopologyAfterFixed = false;
}

void PhysicsWorld::AcceptInxPhyGpuTopologyCandidate(PhysicsDomain &domain)
{
    auto &batch = *domain.nativeTopology->batch;
    AcceptInxPhyGpuLayout(domain, batch);
    AcceptInxPhyGpuPublication(domain, batch.completed, true, {});
    --batch.admissions;
    domain.nativeTopology.reset();
    domain.publishTopologyAfterFixed = false;
}

void PhysicsWorld::PublishFixedTopologyEdits(PhysicsDomain &domain)
{
    if (domain.publishTopologyAfterFixed)
        AcceptInxPhyGpuTopologyCandidate(domain);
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
    domain.proposedSetup = std::move(setup);
    domain.nativeNeedsLayout = true;
    domain.nativeBodyLayoutDirty = false;
    domain.AcceptGpuJointEdits();
    RegisterDomain(domain);
    return true;
}

namespace
{
using namespace physics::inxphygpu;

using GpuCapacityScale = PhysicsDomain::GpuCapacityScale;

GpuCapacityScale BatchCapacityScale(const std::vector<PhysicsDomain *> &members)
{
    GpuCapacityScale scale;
    for (const auto *domain : members) {
        scale.contacts = std::max(scale.contacts, domain->gpuCapacityScale.contacts);
        scale.ccdImpacts = std::max(scale.ccdImpacts, domain->gpuCapacityScale.ccdImpacts);
    }
    return scale;
}

std::pair<InxPhyGpuCollisionCapacity, InxPhyGpuContactSolver>
InxPhyGpuSceneLimits(const InxPhyGpuSceneModel &model, size_t worldCount, GpuCapacityScale capacityScale,
                     const rhi::DeviceCaps &device, uint32_t substeps, bool conservativeCcd = false)
{
    const auto &config = EngineConfig::Get();
    const uint64_t shapes = model.geometries.size();
    const uint64_t scale = capacityScale.contacts;
    if (worldCount == 0 || worldCount > UINT32_MAX || substeps == 0 || shapes > UINT32_MAX)
        throw std::length_error("GPU physics scene exceeds the device index range");
    InxPhyGpuContactSolver solver{};
    solver.conservativeCcd = conservativeCcd;
    solver.rowsPerWorld = 1;
    solver.columnsPerWorld = 12;
    solver.minimumRestitutionSpeed = config.physicsMinVelocityForRestitution;
    solver.linearCastThreshold = config.physicsLinearCastThreshold;
    solver.penetrationSlop = config.physicsPenetrationSlop;
    solver.maxPenetrationRecovery = config.physicsMaxPenetrationDistance;
    solver.maxDepenetrationVelocity = config.physicsMaxDepenetrationVelocity;
    const bool detectContacts = shapes != 0 && model.collision.hasCandidatePairs;
    // Match the independent-scene step: direct dynamics allocates none of the
    // contact/constraint resources below. Body and geometry storage are still
    // validated by their actual recipe ranges.
    const bool needsConstraintResponse =
        detectContacts || !model.model.sceneJoints.empty() || !model.model.jointConstraints.empty() ||
        std::any_of(model.model.bodies.begin(), model.model.bodies.end(),
                    [](const auto &body) { return body.dofs[1] != 0 && body.subtree[3] != 0; });
    if (!needsConstraintResponse)
        return {InxPhyGpuCollisionCapacity{1, 1}, solver};
    const auto multiply = [](uint64_t value, uint64_t factor) {
        return factor && value > UINT64_MAX / factor ? UINT64_MAX : value * factor;
    };
    const auto add = [](uint64_t first, uint64_t second) {
        return first > UINT64_MAX - second ? UINT64_MAX : first + second;
    };
    // Growing resources are bound as whole batch allocations. Keep both their
    // byte ranges and shader word addresses valid, including the final growth
    // step when doubling would otherwise pass the actual device limit.
    const uint64_t words = std::min<uint64_t>(UINT32_MAX, device.portable.maxStorageBufferBinding / 4) / worldCount;
    uint64_t extraRows = model.model.jointConstraints.size();
    uint64_t extraColumns = extraRows * 3;
    for (const auto &body : model.model.bodies) {
        if (!body.dofs[1])
            continue;
        for (uint32_t axis = 0; axis < 6; ++axis) {
            if (body.subtree[3] & (1u << axis)) {
                ++extraRows;
                extraColumns += body.dofs[1];
            }
        }
    }
    if (words / 12 < extraRows || words / 2 < extraColumns)
        throw std::length_error("GPU physics constraints exceed the device storage binding limit");
    // The row record has twelve words; columns and their transpose have two
    // words each, with twelve columns reserved per solver row.
    const uint64_t maxRows = std::min(words / 12 - extraRows, (words / 2 - extraColumns) / 12);
    const bool largeWorldBatch = worldCount > 16;
    const bool compactMultiWorld = worldCount >= 32 && shapes <= 32;
    const bool independentBodies = model.model.articulationDriveOffset == NoModelIndex;
    // Spatial joints reserve up to 32 rows each in hardColumnCapacity; sizing jointRows directly
    // avoids inflating rowsPerContact from 3 to 4 across every contact in independent-body scenes.
    const uint64_t rowsPerJoint = (independentBodies && !compactMultiWorld) ? 32ull : 6ull;
    const uint64_t jointRows = model.jointBindings.size() * rowsPerJoint + (compactMultiWorld ? 4ull : 0ull);
    if (maxRows < jointRows)
        throw std::length_error("GPU physics joints exceed the device storage binding limit");
    int32_t rowsPerContact = (independentBodies && !compactMultiWorld) ? 1 : (compactMultiWorld ? 3 : 4);
    for (const auto &material : model.collision.materials)
        rowsPerContact = std::max(rowsPerContact, material.dimensions[0]);
    uint64_t contactLimit = (maxRows - jointRows) / rowsPerContact;
    // Runtime layouts support contact reporting at every substep. Its buffer
    // also reserves the same bounded swept contacts as the numerical step.
    if (detectContacts) {
        const auto sweptContacts =
            InxPhyGpuCollisionCapacity::SceneImpactCapacity(model.model, capacityScale.ccdImpacts);
        const uint64_t reportLimit = words / (24ull * substeps);
        contactLimit = std::min(contactLimit, words / 40);
        contactLimit = std::min(contactLimit, reportLimit > sweptContacts ? reportLimit - sweptContacts : 0);
    }
    const uint64_t minimumContacts = compactMultiWorld ? 32 : 64;
    if (contactLimit < minimumContacts)
        throw std::length_error("GPU physics contacts exceed the device storage binding limit");
    // Surface narrowphase emits unmerged per-triangle speculative contacts across dynamic bodies,
    // whereas convex/primitive narrowphase clips each pair to at most a 4-point manifold.
    // Single-world scenes quantize shape-derived transient buffer capacities in 256-shape buckets so
    // incremental runtime fracture/spawn steps reuse device-local collision and solver allocations.
    const uint64_t capacityShapes =
        (worldCount == 1 && shapes > 128ull) ? add(shapes, 255ull) & ~uint64_t{255ull} : shapes;
    const bool hasSurfaceMeshes = model.collision.triangleMeshes || model.collision.heightfields;
    const uint64_t midScalePerShape = hasSurfaceMeshes ? 40ull : 24ull;
    const uint64_t singleWorldPerShape =
        capacityShapes > 8200ull ? 16ull : (capacityShapes > 1024ull ? midScalePerShape : 24ull);
    const uint64_t perShapeContacts =
        multiply(compactMultiWorld ? 3ull : (largeWorldBatch ? 8ull : singleWorldPerShape), scale);
    const uint64_t baselineContacts = multiply(capacityShapes, perShapeContacts);
    // Share bounded headroom for dense face contacts across the whole batch.
    constexpr uint64_t batchContactHeadroom = 4096;
    const auto headroom = std::min(baselineContacts, multiply(batchContactHeadroom, scale) / worldCount);
    const uint64_t targetContacts = compactMultiWorld ? baselineContacts : add(baselineContacts, headroom);
    // physicsMaxContactConstraints bounds 4-point manifolds on CPU; scale point-contact capacity accordingly.
    const uint64_t surfaceTarget =
        (capacityShapes > 1024ull && hasSurfaceMeshes && !largeWorldBatch)
            ? targetContacts
            : (largeWorldBatch ? 0ull : multiply(capacityShapes * singleWorldPerShape, scale));
    const uint64_t maxPointContacts = std::min(
        contactLimit,
        std::max(
            minimumContacts,
            std::max(multiply(uint64_t{config.physicsMaxContactConstraints} * (largeWorldBatch ? 1ull : 4ull), scale),
                     surfaceTarget)));
    const auto contacts = std::clamp(targetContacts, minimumContacts, maxPointContacts);
    const auto rows = contacts * rowsPerContact + jointRows;
    const uint64_t singleWorldCandidateMult = capacityShapes > 8200ull ? 48ull : 96ull;
    const uint64_t candidateMult = compactMultiWorld ? 8ull : (largeWorldBatch ? 16ull : singleWorldCandidateMult);
    const auto candidates = std::min(words / 4, std::max(contacts, multiply(capacityShapes * candidateMult, scale)));
    const InxPhyGpuCollisionCapacity collision{static_cast<uint32_t>(candidates), static_cast<uint32_t>(contacts),
                                               capacityScale.ccdImpacts};
    solver.rowsPerWorld = static_cast<uint32_t>(rows);
    solver.columnsPerWorld = static_cast<uint32_t>(rows * 12);
    return {collision, solver};
}

std::optional<GpuCapacityScale> NextGpuCapacityScale(const InxPhyGpuSceneModel &model, const GpuSceneRuntime &runtime,
                                                     GpuCapacityScale scale, uint32_t status,
                                                     const rhi::DeviceCaps &device, uint32_t &substeps, bool refineTime)
{
    const auto old = runtime.CollisionCapacity();
    const auto rows = runtime.ConstraintRowCapacity();
    constexpr uint32_t candidates = 1u, contacts = 2u, constraints = 4u;
    // The CCD schedule is unrolled into indirect dispatches. Bound its growth
    // independently of the (much larger) contact and constraint buffers.
    scale.ccdImpacts = old.ccdImpactScale;
    bool needsShorterInterval = status == SceneCcdUnresolvedSweep;
    if (status & SceneCcdImpactCapacityExceeded) {
        // Secondary bodies can dominate a sweep started by one projectile.
        // A fixed scale limit would cap that world at just 48 impacts,
        // despite supporting 256 rounds for a scene with eight sources.
        const uint32_t rounds = InxPhyGpuCollisionCapacity::SceneImpactCapacity(model.model, scale.ccdImpacts);
        const uint32_t next = InxPhyGpuCollisionCapacity::SceneImpactCapacity(model.model, scale.ccdImpacts * 2u);
        if (next > rounds)
            scale.ccdImpacts *= 2;
        else if (status == SceneCcdImpactCapacityExceeded)
            needsShorterInterval = true;
        else
            return std::nullopt;
    }
    if (needsShorterInterval) {
        // Only retry the uncommitted tick. A short interval bounds angular
        // travel and lets the manifold solver settle a new contact before
        // another high-speed impact. Never publish a partial sweep.
        constexpr uint32_t coarse = 4, fine = 32;
        if (!refineTime || substeps >= fine)
            return std::nullopt;
        substeps = substeps < coarse ? coarse : fine;
        // A fresh impact budget per short interval avoids multiplying the
        // largest unrolled schedule by 32. Grow it only on actual overflow.
        if (substeps == fine)
            scale.ccdImpacts = 1;
    }
    try {
        for (;;) {
            const auto [next, solver] = InxPhyGpuSceneLimits(model, 1, scale, device, substeps);
            if (next.candidatesPerWorld >= old.candidatesPerWorld && next.contactsPerWorld >= old.contactsPerWorld &&
                solver.rowsPerWorld >= rows &&
                (!(status & candidates) || next.candidatesPerWorld > old.candidatesPerWorld) &&
                (!(status & contacts) || next.contactsPerWorld > old.contactsPerWorld) &&
                (!(status & constraints) || solver.rowsPerWorld > rows))
                return scale;
            if (scale.contacts == UINT32_MAX)
                return std::nullopt;
            scale.contacts = scale.contacts > UINT32_MAX / 2 ? UINT32_MAX : scale.contacts * 2;
        }
    } catch (const std::length_error &) {
        // Let the normal final-failure path publish any accepted prefix first.
        return std::nullopt;
    }
}

std::shared_ptr<InxPhyGpuSceneRuntime>
CreateInxPhyGpuRuntime(FrameWorkOwner &work, rhi::ComputeHost &host, const InxPhyGpuSceneModel &model,
                       std::vector<InxPhyGpuRegisteredWorld> worlds, PhysicsFixedInputs input, uint32_t substeps,
                       const std::vector<InxPhyGpuScenePredecessor> &predecessors = {},
                       GpuCapacityScale capacityScale = {}, bool conservativeCcd = false)
{
    const auto [collision, solver] = InxPhyGpuSceneLimits(model, worlds.size(), capacityScale,
                                                          host.device.GetCapabilities(), substeps, conservativeCcd);
    const auto commandCapacity =
        std::clamp<uint32_t>(static_cast<uint32_t>(model.model.dimensions.state[2]), 16u, 8192u);
    return std::make_shared<InxPhyGpuSceneRuntime>(
        work, host, PhysicsShaderTarget(host), model, std::move(worlds), input.duration,
        ModelVector{input.gravity.x, input.gravity.y, input.gravity.z}, collision, solver, commandCapacity, true,
        substeps, InxPhyGpuRayBatchLayout{}, predecessors);
}
} // namespace

std::pair<uint32_t, std::shared_ptr<rhi::PreparedComputeBatch>>
PhysicsWorld::PrepareCoreScenePrograms(bool independentRigidDynamics, bool sceneDynamics, bool triangleMeshes)
{
    RequireOwnerThread();
    if (!m_initialized || !m_gpuHost)
        return {0, {}};
    const auto substeps = EngineConfig::Get().physicsCollisionSteps;
    if (substeps <= 0)
        throw std::invalid_argument("Physics substeps must be positive");
    return physics::inxphygpu::InxPhyGpuStep::PrepareCoreScenePrograms(
        *m_gpuHost, PhysicsShaderTarget(*m_gpuHost), substeps, independentRigidDynamics, sceneDynamics, triangleMeshes);
}

struct PhysicsWorld::StartupGpuArchive
{
    JobHandle read;
    std::vector<ShaderTargetCode> programs;
};

void PhysicsWorld::LoadGpuProgramArchive(const std::string &path)
{
    RequireOwnerThread();
    if (!m_gpuHost)
        throw std::logic_error("Loading InxPhyGPU programs requires an initialized GPU backend");
    const auto target = PhysicsShaderTarget(*m_gpuHost);
    if (!physics::inxphygpu::HasInxPhyGpuArchive(target))
        physics::inxphygpu::PublishInxPhyGpuArchive(physics::inxphygpu::ReadInxPhyGpuArchive(path, target));
}

void PhysicsWorld::PrepareStartupGpuPrograms(const std::string &path)
{
    RequireOwnerThread();
    if (!m_initialized || !m_gpuHost)
        throw std::logic_error("Preparing InxPhyGPU programs requires an initialized GPU backend");
    const auto target = PhysicsShaderTarget(*m_gpuHost);
    auto pending = std::make_shared<StartupGpuArchive>();
    if (!JobSystem::IsAvailable() || JobSystem::Get().IsInline()) {
        // Inline hosts have no worker that can service a pending archive.
        LoadGpuProgramArchive(path);
    } else if (!physics::inxphygpu::HasInxPhyGpuArchive(target)) {
        // The worker owns only CPU data. Shutdown can drop its ticket without
        // racing a device, a new session, or the published program table.
        pending->read = JobSystem::Get().Schedule(
            [pending, path, target] { pending->programs = physics::inxphygpu::ReadInxPhyGpuArchive(path, target); },
            JobDomain::Asset, JobPriority::Normal, JobAffinity::WorkerOnly);
    }
    m_startupGpuArchive = std::move(pending);
}

bool PhysicsWorld::PollStartupGpuPrograms(bool urgent)
{
    if (!m_gpuHost)
        return true;
    if (m_startupGpuArchive) {
        RequireOwnerThread();
        if (!urgent && m_startupGpuArchive->read.IsValid() && !m_startupGpuArchive->read.IsComplete())
            return false;
        auto ready = std::move(m_startupGpuArchive);
        if (ready->read.IsValid()) {
            JobSystem::Get().Wait(ready->read);
            physics::inxphygpu::PublishInxPhyGpuArchive(std::move(ready->programs));
        }
        auto &host = *m_gpuHost;
        // Software adapters JIT on the CPU. Their scenes request just the
        // pipelines required by the active topology.
        if (host.device.GetCapabilities().adapterType != rhi::AdapterType::Cpu)
            m_startupGpuPrograms =
                physics::inxphygpu::InxPhyGpuStep::PrepareStartupPrograms(host, PhysicsShaderTarget(host));
    }
    if (!m_startupGpuPrograms)
        return true;
    // The archive can contain hundreds of variants. Background startup uses a
    // bounded window while entering GPU Play queues all remaining variants onto
    // the worker pool before Frame 0 simulation begins.
    const auto workers = JobSystem::IsAvailable() ? JobSystem::Get().GetWorkerCount() : 0u;
    const size_t window = urgent ? 512u : std::clamp(workers * 2u, 4u, 24u);
    if (!m_startupGpuPrograms->PreparePipelineWindow(window))
        return false;
    m_startupGpuPrograms.reset();
    INXLOG_INFO("InxPhyGPU startup pipelines ready");
    return true;
}

std::pair<bool, std::shared_ptr<rhi::PreparedComputeBatch>> PhysicsWorld::PrepareScenePrograms(Scene *scene)
{
    RequireOwnerThread();
    if (!scene)
        throw std::invalid_argument("Physics program preparation requires a Scene");
    auto &world = *scene->GetRuntimeWorld();
    auto &domain = *world.physics;
    if (!m_initialized || !domain.UsesGpu() || !m_gpuHost || world.simulation.isPlaying)
        return {true, {}};
    const WorldExecutionScope scope(&world);
    EnsureSceneBodiesRegistered(scene);
    if (domain.bodyIds.empty())
        return {true, {}};
    auto setup = CaptureInxPhyGpuSceneSetup(domain, false);
    if (!setup)
        return {false, {}};
    const auto substeps = EngineConfig::Get().physicsCollisionSteps;
    if (substeps <= 0)
        throw std::invalid_argument("Physics substeps must be positive");
    const auto [capacity, solver] =
        InxPhyGpuSceneLimits(*setup->model, 1, domain.gpuCapacityScale, m_gpuHost->device.GetCapabilities(), substeps);
    return {true,
            physics::inxphygpu::InxPhyGpuStep::PreparePrograms(
                *m_gpuHost, PhysicsShaderTarget(*m_gpuHost), setup->model->model, *setup->world.initial,
                {world.simulation.fixedTimeStep, domain.gravity}, setup->model->collision, capacity, solver, substeps)};
}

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
            const auto &model = first.SetupForGpuAdmission()->model;
            batch->model = model;
            const auto capacityScale = BatchCapacityScale(members);
            if (members.size() == 1 && first.nativeSetup) {
                const auto [collision, solver] = InxPhyGpuSceneLimits(*model, members.size(), capacityScale,
                                                                      m_gpuHost->device.GetCapabilities(), substeps);
                batch->runtime = first.nativeRuntime->Rebuild(
                    *first.SetupForGpuAdmission(), *first.nativeFixedPublication, input, substeps, collision, solver);
            } else {
                std::vector<InxPhyGpuRegisteredWorld> worlds;
                std::vector<InxPhyGpuScenePredecessor> predecessors;
                worlds.reserve(members.size());
                predecessors.reserve(members.size());
                for (const auto *domain : members) {
                    worlds.push_back(domain->SetupForGpuAdmission()->world);
                    predecessors.push_back({domain->nativeFixedPublication.get(), domain->nativeRuntime.get()});
                }
                batch->runtime = CreateInxPhyGpuRuntime(*m_gpuWork, *m_gpuHost, *model, std::move(worlds), input,
                                                        substeps, predecessors, capacityScale);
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

bool PhysicsWorld::PrepareRetainedSceneTopology(PhysicsDomain &domain, bool synchronous)
{
    RequireOwnerThread();
    RequireHealthyStep(domain);
    if (domain.nativeLayoutEpoch != domain.owner.simulation.simulationEpoch)
        (void)PollInxPhyGpuTopology(domain, false);
    if (!AdvanceInxPhyGpuEdit(domain, synchronous))
        return false;
    FlushAuthoring(domain);
    if (domain.nativeTopology && (domain.nativeBodyLayoutDirty || domain.gpuJointLayoutDirty))
        DiscardInxPhyGpuTopologyCandidate(domain);
    if (!domain.nativeTopology) {
        const auto substeps = EngineConfig::Get().physicsCollisionSteps;
        if (substeps <= 0)
            throw std::invalid_argument("Physics substeps must be positive");
        const auto capture = [&] {
            bool resident = true;
            domain.owner.stores.physics->ForEachAliveActor([&](const PhysicsActorData &actor) {
                if (actor.runtimeWorld != &domain.owner || actor.sceneSuspended || actor.bodyId != UINT32_MAX ||
                    !actor.owner->IsActiveInHierarchy() ||
                    (!actor.primaryCollider && !(actor.rigidbody && actor.rigidbody->IsEnabled())))
                    return;
                bool cooking = false;
                for (const auto *collider : actor.colliders) {
                    if (const auto *mesh = dynamic_cast<const MeshCollider *>(collider);
                        mesh && mesh->IsEnabled() && mesh->GetGameObject()->IsActiveInHierarchy()) {
                        if (!mesh->GetShapeError().empty())
                            throw std::invalid_argument(mesh->GetShapeError());
                        cooking |= mesh->IsCooking();
                    }
                }
                if (!cooking)
                    throw std::runtime_error("Scene replacement could not prepare physics for " +
                                             actor.owner->GetName());
                resident = false;
            });
            return resident && EnsureStaticBoundaries(domain) && StageInxPhyGpuSetup(domain);
        };
        if (!capture()) {
            if (!synchronous)
                return false;
            MeshCollider::FlushCompletedCooking(true);
            FlushAuthoring(domain);
            if (!capture())
                throw std::runtime_error("Scene replacement has incomplete GPU physics geometry");
        }
        LaunchInxPhyGpuTopologies({&domain}, static_cast<uint32_t>(substeps));
    }
    return AdvanceInxPhyGpuTopologyCandidate(domain, synchronous);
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
    const auto &latestQueued = rendering.pendingAsync ? rendering.pendingAsync : rendering.ready;
    if (latestQueued && latestQueued->numericalGeneration == generation && latestQueued->keys == keys) {
        return {};
    }
    const bool reuseAccepted = rendering.acceptedKeys == keys && RenderAuthorsCommitted(domain);
    if (!numericalChange && reuseAccepted)
        return {};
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
        m_gpuRenderProgram = std::make_unique<PhysicsGpuRenderPoses>(*m_gpuHost, PhysicsShaderTarget(*m_gpuHost));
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
    for (const auto &job : jobs)
        job->pendingAsyncSeal = true;
    return {std::move(batch.uploads), std::move(batch.dispatches),
            [jobs = std::move(jobs), exports = std::move(exports),
             output = std::move(batch.output)](rhi::SubmissionTicket producer) {
                PhysicsGpuRenderBindings::SealDeviceExports(exports, *output, producer);
                for (const auto &job : jobs)
                    job->pendingAsyncSeal = false;
            }};
}

} // namespace

void PhysicsWorld::AcceptInxPhyGpuPublication(
    PhysicsDomain &domain, std::shared_ptr<const physics::inxphygpu::InxPhyGpuFixedPublication> publication,
    bool numericalChange, const std::shared_ptr<PhysicsGpuRenderJob> &job)
{
    if (publication) {
        domain.nativeFixedPublication = std::move(publication);
    }
    if (numericalChange) {
        domain.queryGeneration.fetch_add(1, std::memory_order_release);
        domain.requestedMotion.clear();
        domain.cachedJointMotion.clear();
    }
    if (job && job->output) {
        job->numericalGeneration = domain.queryGeneration.load(std::memory_order_acquire);
        if (job->pendingAsyncSeal) {
            domain.rendering.pendingAsync = job;
        } else {
            domain.rendering.pendingAsync.reset();
            domain.rendering.ready = job;
        }
    }
}

void PhysicsDomain::BeginInxPhyGpuFixed(ContactStreamIdentity identity, PhysicsFixedInputs input)
{
    auto &physics = PhysicsWorld::Instance();
    physics.RequireOwnerThread();
    physics.RequireHealthyStep(*this);
    ConsumeRestoredJointReactions();
    if (!SetupForGpuAdmission() || retiring || nativeEdit || nativeFixedAdmission || gpuJointLayoutDirty ||
        identity.worldId != owner.id || identity.simulationEpoch != owner.simulation.simulationEpoch)
        throw std::logic_error("inxphygpu fixed admission requires its live scene layout and fixed identity");
    auto policy = physics.CaptureContactPolicy(*this);
    auto edits = CaptureGpuJointEdits();
    if (hotTrackedEpoch != owner.simulation.simulationEpoch || hotTrackedRevision != bodyIdentityRevision) {
        if (hotTrackedEpoch != owner.simulation.simulationEpoch) {
            hotTrackedBodies.clear();
            hotTrackedRows.reset();
            hotTrackedEpoch = owner.simulation.simulationEpoch;
        }
        hotTrackedRevision = bodyIdentityRevision;
        const auto preEnrollObject = [&](GameObject *obj) {
            if (!obj || !obj->IsActiveInHierarchy() || hotTrackedBodies.size() >= 512)
                return;
            if (auto *rb = obj->GetComponent<Rigidbody>(); rb && rb->IsEnabled()) {
                const uint32_t bodyId = rb->GetBodyId();
                if (bodyId != UINT32_MAX)
                    physics.EnrollHotTrackedBody(*this, bodyId);
            }
        };
        const auto preEnrollScene = [&](Scene *scene) {
            if (!scene)
                return;
            for (const auto &handle : scene->GetFixedUpdateObjects()) {
                if (hotTrackedBodies.size() >= 512)
                    break;
                preEnrollObject(scene->ResolveGameObject(handle));
            }
            for (GameObject *obj : scene->GetPyComponentObjects()) {
                if (hotTrackedBodies.size() >= 512)
                    break;
                preEnrollObject(obj);
            }
        };
        for (const auto &scene : owner.scenes.loaded)
            preEnrollScene(scene.get());
        preEnrollScene(owner.scenes.persistent.get());
    }
    // Contact callbacks and impulse streams consume every Fixed tick. The
    // resident window stores reports only for its final tick, so those readers
    // require individual admissions rather than discarding intermediate reports.
    const auto fixedTicks = participants.empty() && nextFixedMotion.empty() && !policy.RequiresEveryFixedTick() &&
                                    gpuObservedJointCount == 0
                                ? requestedFixedTicks
                                : 1u;
    auto motion = std::exchange(nextFixedMotion, {});
    // Pack observations into the same fixed-step readback. An explicit
    // selection (e.g. AI) need not include the bodies read by other scripts.
    if (hotTrackedSteps && !hotTrackedBodies.empty()) {
        if (!hotTrackedRows)
            hotTrackedRows = std::make_shared<PhysicsFixedMotionRows>(
                PhysicsFixedMotionRows{hotTrackedBodies, PhysicsStateFields::All});
        motion.push_back(hotTrackedRows);
        if (--hotTrackedSteps == 0) {
            hotTrackedBodies.clear();
            hotTrackedRows.reset();
        }
    }
    if (stickyFixedMotion) {
        if (stickyFixedMotionEpoch == owner.simulation.simulationEpoch &&
            stickyFixedMotionRevision == bodyIdentityRevision && stickyFixedMotionSteps > 0) {
            --stickyFixedMotionSteps;
            motion.push_back(stickyFixedMotion);
        } else {
            stickyFixedMotion.reset();
            stickyFixedMotionSteps = 0;
        }
    }
    if (!freshMotionBodies.empty()) {
        // Never add a submission or extend the lease for newly staged bodies.
        // The shared motion plan skips bodies withdrawn before admission.
        if (!motion.empty()) {
            auto fields = static_cast<uint32_t>(PhysicsStateFields::None);
            for (const auto &request : motion)
                fields |= static_cast<uint32_t>(request->fields);
            motion.push_back(std::make_shared<PhysicsFixedMotionRows>(
                PhysicsFixedMotionRows{std::move(freshMotionBodies), static_cast<PhysicsStateFields>(fields)}));
        }
        freshMotionBodies.clear();
    }
    // A view consumes the final accepted pose of the frame. It can share the
    // final output of a resident window without adding a per-tick barrier.
    if (auto views = physics.CaptureGpuViewMotion())
        motion.push_back(std::move(views));
    std::vector<uint64_t> joints;
    if (!hotTrackedJoints.empty()) {
        if (hotTrackedJointsEpoch == owner.simulation.simulationEpoch && stickyFixedJointsSteps > 0) {
            --stickyFixedJointsSteps;
            joints = hotTrackedJoints;
        } else {
            hotTrackedJoints.clear();
            stickyFixedJointsSteps = 0;
        }
    }
    const bool canQuiescentSkip = nativeRuntime && !nativeNeedsLayout && gpuBodyCommands.empty() &&
                                  gpuImpulseBatches.empty() && edits.empty() && !policy.RequiresEveryFixedTick() &&
                                  participants.empty() && motion.empty() && joints.empty() && !recordConstraints &&
                                  nativeRuntime->CanSkipQuiescentFixed(identity, input);
    auto job = physics.CaptureGpuRenderJob(*this, !canQuiescentSkip);
    const bool numericalChange = !canQuiescentSkip || static_cast<bool>(job);
    nativeFixedAdmission.emplace(InxPhyGpuFixedAdmission{identity,
                                                         input,
                                                         std::move(policy),
                                                         std::move(job),
                                                         std::exchange(gpuBodyCommands, {}),
                                                         std::move(edits),
                                                         std::exchange(gpuImpulseBatches, {}),
                                                         participants,
                                                         {},
                                                         fixedTicks,
                                                         std::move(motion),
                                                         std::move(joints),
                                                         0,
                                                         numericalChange});
    nativeFixedAdmission->recordConstraints = recordConstraints;
    nativeFixedAdmission->collisionSteps = admittedSubsteps;
    nativeFixedAdmission->initialImpactScale = gpuCapacityScale.ccdImpacts;
    lastStepSubmitNs = lastStepCompleteNs = lastStepDeviceNs = 0;
    lastStepInitialization = {};
    lastStepSubmission = {};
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
        if ((!batch->initialize && (batch->begin || !batch->admissions)) || !batch->HasExecutionTurn())
            continue;
        // A rebuilt scene may already have submitted its initialization while
        // BeginFixed is queued behind it. Only wait on that actual submission.
        const auto result = batch->begin ? batch->runtime->WaitForSubmittedReceipt(timeoutNanoseconds)
                                         : batch->runtime->WaitForProgress(timeoutNanoseconds);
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
    const auto groups = GroupInxPhyGpuModels(pending, [](const auto &world, const auto &first) {
        return world.admittedSubsteps == first.admittedSubsteps && !world.nativeFixedAdmission->capacityRetry &&
               !first.nativeFixedAdmission->capacityRetry;
    });
    const bool pausedGroup = collectPausedGroup && SceneManager::Instance().NeedsPausedStepObservation();
    bool dispatched = false;
    for (const auto &members : groups) {
        const auto &first = *members.front();
        bool waitOnPausedPeer = false;
        if (pausedGroup && first.owner.simulation.pausedStepPending && !first.nativeFixedAdmission->capacityRetry) {
            std::lock_guard domainsLock(m_domainsMutex);
            waitOnPausedPeer = std::any_of(m_domains.begin(), m_domains.end(), [&](const auto *peer) {
                if (peer->nativeFixedAdmission || !peer->owner.simulation.pausedStepPending)
                    return false;
                const auto *predecessor = peer->nativeTopology ? peer->nativeTopology->batch.get()
                                          : peer->nativeEdit   ? peer->nativeEdit->batch.get()
                                                               : nullptr;
                if (!predecessor || predecessor->error)
                    return false;
                const auto &model = peer->SetupForGpuAdmission()->model;
                const auto &admitted = first.SetupForGpuAdmission()->model;
                return model == admitted || model->MatchesForBatching(*admitted);
            });
        }
        if (waitOnPausedPeer) {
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
            const auto substeps = members.front()->nativeFixedAdmission->collisionSteps;
            const auto &model = members.front()->SetupForGpuAdmission()->model;
            batch->model = model;
            // A withdrawn runtime can outlive its enrollment while its last GPU ticket retires.
            auto runtime = first.nativeSetup ? first.nativeRuntime : nullptr;
            std::vector<GpuSceneRuntime::FixedMember> fixedMembers;
            fixedMembers.reserve(members.size());
            for (const auto *domain : members) {
                const auto &admission = *domain->nativeFixedAdmission;
                fixedMembers.push_back({admission.identity, admission.input, UINT32_MAX, admission.contacts});
            }
            const bool reuse = runtime &&
                               std::all_of(members.begin(), members.end(),
                                           [&](const auto *domain) {
                                               return runtime == domain->nativeRuntime && !domain->nativeNeedsLayout;
                                           }) &&
                               runtime->ResolveReusableFixedMembers(fixedMembers, substeps);
            if (!reuse) {
                const auto capacityScale = BatchCapacityScale(members);
                const auto input = members.front()->nativeFixedAdmission->input;
                const bool conservativeCcd = first.nativeFixedAdmission->conservativeCcd;
                if (members.size() == 1 && runtime) {
                    const auto [collision, solver] =
                        InxPhyGpuSceneLimits(*model, members.size(), capacityScale, m_gpuHost->device.GetCapabilities(),
                                             substeps, conservativeCcd);
                    auto &admission = *members.front()->nativeFixedAdmission;
                    const auto *previous = admission.retryPublication ? admission.retryPublication.get()
                                                                      : first.nativeFixedPublication.get();
                    runtime = runtime->Rebuild(*first.SetupForGpuAdmission(), *previous, input, substeps, collision,
                                               solver, admission.retryState);
                    admission.retryState.clear();
                    admission.retryPublication.reset();
                } else {
                    std::vector<InxPhyGpuRegisteredWorld> worlds;
                    std::vector<InxPhyGpuScenePredecessor> predecessors;
                    worlds.reserve(members.size());
                    predecessors.reserve(members.size());
                    for (const auto *domain : members) {
                        worlds.push_back(domain->SetupForGpuAdmission()->world);
                        predecessors.push_back({domain->nativeFixedPublication.get(), domain->nativeRuntime.get()});
                    }
                    runtime = CreateInxPhyGpuRuntime(*m_gpuWork, *m_gpuHost, *model, std::move(worlds), input, substeps,
                                                     predecessors, capacityScale, conservativeCcd);
                }
                for (auto &member : fixedMembers)
                    member.row = runtime->EnrolledRow(member.identity.worldId);
                batch->initialize = true;
            }

            bool captureContacts = false;
            bool recordConstraints = false;
            uint32_t fixedTicks = members.front()->nativeFixedAdmission->fixedTicks;
            float fixedDuration = members.front()->nativeFixedAdmission->input.duration;
            for (const auto *domain : members) {
                fixedTicks = std::min(fixedTicks, domain->nativeFixedAdmission->fixedTicks);
                fixedDuration = std::min(fixedDuration, domain->nativeFixedAdmission->input.duration);
                recordConstraints |= domain->nativeFixedAdmission->recordConstraints;
            }
            const bool allPausedExplicitStep = std::all_of(members.begin(), members.end(), [](const auto *domain) {
                return domain->owner.simulation.isPaused && domain->owner.simulation.pausedStepPending;
            });
            fixedTicks = reuse ? (allPausedExplicitStep ? fixedTicks
                                                        : runtime->ResidentFixedTickLimit(fixedTicks, fixedDuration))
                               : 1;
            if (recordConstraints)
                fixedTicks = 1;
            std::vector<PhysicsSceneBodyCommand> commands;
            std::vector<InxPhyGpuSceneJointUpdate> edits;
            std::vector<InxPhyGpuSceneImpulseBatch> deviceImpulses;
            std::vector<InxPhyGpuSceneParticipants> participants;
            std::vector<PhysicsGpuRenderConsumer> consumers;
            std::vector<GpuSceneRuntime::FixedMotionRequest> motion;
            std::vector<GpuSceneRuntime::FixedJointRequest> joints;
            for (size_t member = 0; member < members.size(); ++member) {
                auto *domain = members[member];
                auto &admission = *domain->nativeFixedAdmission;
                auto &fixed = fixedMembers[member];
                admission.batchRow = fixed.row;
                // A reused runtime may have initialized during scene loading or an earlier Fixed.
                // Recompute this for each attempt so only the rebuilding members count a retry.
                admission.initializesLayout = !reuse;
                admission.fixedTicks = fixedTicks;
                if (!admission.capacityRetry)
                    admission.remainingTicks = fixedTicks;
                admission.identity.fixedStepIndex += fixedTicks - 1;
                fixed.identity = admission.identity;
                captureContacts |= admission.contacts.Requested();
                // A retry reuses this exact admitted prefix. Project stages
                // can already have written state when collision capacity fails.
                admission.mayResize = admission.participants.empty() && admission.deviceImpulses.empty();
                const auto append = [&](auto &target, auto &values) {
                    if (admission.mayResize)
                        target.insert(target.end(), values.begin(), values.end());
                    else
                        target.insert(target.end(), std::make_move_iterator(values.begin()),
                                      std::make_move_iterator(values.end()));
                };
                append(commands, admission.commands);
                append(edits, admission.jointEdits);
                append(deviceImpulses, admission.deviceImpulses);
                if (!admission.participants.empty())
                    participants.push_back({domain->owner.id, std::move(admission.participants)});
                if (admission.renderJob)
                    consumers.push_back({domain, admission.renderJob, admission.identity});
                if (!admission.motion.empty())
                    motion.push_back(
                        {domain->owner.id, admission.mayResize ? admission.motion : std::move(admission.motion)});
                if (!admission.joints.empty())
                    joints.push_back(
                        {domain->owner.id, admission.mayResize ? admission.joints : std::move(admission.joints)});
            }
            std::optional<GpuSceneRuntime::FixedParticleRequest> particleReq;
            if (members.size() == 1) {
                auto *domain = members.front();
                if (!domain->nativeFixedAdmission->capacityRetry && domain->nativeFixedAdmission->numericalChange &&
                    domain->stickyParticleSteps > 0) {
                    const auto *priorPub = domain->nativeFixedPublication.get();
                    std::shared_ptr<const particle::GpuParticleCollisionDevicePayload> priorPubPayload;
                    if (priorPub && priorPub->precomputedParticles &&
                        priorPub->precomputedParticles->scene == domain->stickyParticleScene) {
                        const auto &priorPre = *priorPub->precomputedParticles;
                        priorPubPayload = priorPre.stationary           ? priorPre.stationary
                                          : priorPre.movingFromPriorPub ? priorPre.movingFromPriorPub
                                          : priorPre.movingFromSticky   ? priorPre.movingFromSticky
                                                                        : priorPre.movingFromStickyAlt;
                    }
                    if (!priorPubPayload && priorPub && domain->stickyParticlePrevious &&
                        domain->stickyParticlePrevious->sourcePublication.get() == priorPub) {
                        priorPubPayload = domain->stickyParticlePrevious;
                    }
                    if (domain->stickyParticleEpoch == domain->owner.simulation.simulationEpoch &&
                        !domain->stickyParticleConsumer.expired() && domain->stickyParticleScene &&
                        domain->owner.scenes.active == domain->stickyParticleScene) {
                        --domain->stickyParticleSteps;
                        const uint64_t baseRev = std::max<uint64_t>(1u, domain->stickyParticleNextRevision);
                        domain->stickyParticleNextRevision = baseRev + 4u;
                        particleReq.emplace(GpuSceneRuntime::FixedParticleRequest{
                            fixedMembers.front().row, fixedMembers.front().identity, domain->stickyParticleScene,
                            priorPub, std::move(priorPubPayload), domain->stickyParticlePrevious,
                            domain->stickyParticlePreviousAlt, baseRev});
                    } else {
                        domain->stickyParticleConsumer.reset();
                        domain->stickyParticleScene = nullptr;
                        domain->stickyParticlePrevious.reset();
                        domain->stickyParticlePreviousAlt.reset();
                        domain->stickyParticleSteps = 0;
                    }
                }
            }
            GpuSceneRuntime::FixedOutputPreparation prepareOutput;
            if (!consumers.empty() || !motion.empty() || !joints.empty() || particleReq.has_value())
                prepareOutput = [this, runtime = runtime.get(), consumers = std::move(consumers),
                                 motion = std::move(motion), joints = std::move(joints),
                                 particleReq = std::move(particleReq)](const auto &poses) mutable {
                    auto &program = EnsureGpuRenderPoses();
                    auto output = consumers.empty() ? GpuSceneRuntime::FixedOutput{}
                                                    : PrepareInxPhyGpuRender(poses, consumers, program);
                    if (!motion.empty())
                        runtime->AppendFixedMotion(output, poses, std::move(motion), program);
                    if (!joints.empty())
                        runtime->AppendFixedJoints(output, poses, std::move(joints));
                    if (particleReq.has_value())
                        runtime->AppendFixedParticles(output, *particleReq);
                    return output;
                };
            batch->runtime = runtime;
            // Ordinary Fixed consumes the initialized state on the device. Only external
            // stages and capacity handoffs need the separate initialization boundary.
            if (batch->initialize && participants.empty() && deviceImpulses.empty() && !recordConstraints &&
                !runtime->HasCapacityHandoff())
                batch->initialize = false;
            batch->begin = [runtime = runtime.get(), captureContacts, recordConstraints, fixedTicks,
                            fixedMembers = std::move(fixedMembers), commands = std::move(commands),
                            edits = std::move(edits), deviceImpulses = std::move(deviceImpulses),
                            prepareOutput = std::move(prepareOutput),
                            participants = std::move(participants)]() mutable {
                runtime->BeginFixed(fixedMembers, commands, false, captureContacts, edits, std::move(prepareOutput),
                                    deviceImpulses, participants, fixedTicks, recordConstraints);
            };
            EnqueueGpuSceneBatch(batch);
        } catch (...) {
            batch->error = std::current_exception();
        }
    }
    return dispatched;
}

void PhysicsWorld::SetInxPhyGpuConstraintRecording(bool enabled)
{
    RequireOwnerThread();
    auto &domain = CurrentDomain();
    if (enabled && !domain.UsesGpu())
        throw std::invalid_argument("Constraint recording requires an InxPhyGPU world");
    domain.recordConstraints = enabled;
}

std::shared_ptr<const physics::inxphygpu::InxPhyGpuConstraintTape>
PhysicsWorld::GetInxPhyGpuConstraintTape(uint32_t &worldRow, uint64_t &fixedStep) const
{
    RequireOwnerThread();
    const auto &domain = CurrentDomain();
    const auto &publication = domain.nativeFixedPublication;
    if (!publication || !publication->constraintTape)
        return {};
    worldRow = publication->WorldRow(domain.owner.id);
    const auto &world = publication->worlds[worldRow];
    if (world.status != 0 || !world.HasAcceptedOutput() ||
        world.identity.simulationEpoch != domain.owner.simulation.simulationEpoch)
        return {};
    fixedStep = world.identity.fixedStepIndex;
    return publication->constraintTape;
}

bool PhysicsDomain::PublishInxPhyGpuFixed()
{
    PhysicsWorld::Instance().RequireOwnerThread();
    ConsumeRestoredJointReactions();
    auto &admission = nativeFixedAdmission.value();
    const auto &completed = admission.batch->completed;
    if (!completed)
        return false;
    const auto &result = completed->worlds.at(admission.batchRow);
    const auto &id = admission.identity;
    if (result.identity.worldId != id.worldId || result.identity.simulationEpoch != id.simulationEpoch ||
        result.attemptedFixedStepIndex != id.fixedStepIndex ||
        (result.status == 0 && result.identity.fixedStepIndex != id.fixedStepIndex))
        throw std::runtime_error("inxphygpu did not complete the admitted scene fixed step");
    auto retryState = completed->TakeCapacityState(admission.batchRow);
    const auto attemptStart = id.fixedStepIndex - admission.fixedTicks + 1;
    if (const auto &runtime = admission.batch->runtime) {
        if (admission.initializesLayout)
            lastStepInitialization.Append(runtime->InitializationTiming());
        if (lastStepSubmitNs == 0)
            lastStepSubmitNs = runtime->LastFixedSubmitNs();
        lastStepCompleteNs = runtime->LastFixedCompleteNs();
        lastStepSubmission.Append(runtime->SubmissionTiming());
        lastStepDeviceNs += runtime->LastFixedDeviceNs();
    }

    auto &physics = PhysicsWorld::Instance();
    if (result.HasAcceptedOutput()) {
        if (admission.contacts.Requested())
            completed->PublishContacts(admission.batchRow, contacts, admission.contacts);
        else
            contacts.PublishEmpty(result.identity);
        physics.AcceptInxPhyGpuLayout(*this, *admission.batch);
        physics.AcceptInxPhyGpuPublication(*this, completed, admission.numericalChange, admission.renderJob);
        if (const auto reactions = completed->ObservedJointReactions(owner.id))
            for (auto *entry = reactions->first; entry != reactions->second; ++entry)
                AcceptJointReaction(*entry);
        completedFixedTicks += result.completedTicks;
        admission.remainingTicks -= result.completedTicks;
        if (admission.conservativeCcd) {
            // Never reuse an emergency solver or its impact budget for a later tick.
            gpuCapacityScale.ccdImpacts = admission.initialImpactScale;
            nativeNeedsLayout = true;
        }
    }

    uint32_t nextSubsteps = admission.collisionSteps;
    const bool canRetry = admission.mayResize && result.CanRetryFromAcceptedState();
    const bool ccdFailure = result.status == physics::inxphygpu::SceneCcdImpactCapacityExceeded ||
                            result.status == physics::inxphygpu::SceneCcdUnresolvedSweep;
    auto nextScale = canRetry && !(ccdFailure && admission.conservativeCcd)
                         ? NextGpuCapacityScale(*admission.batch->model, *admission.batch->runtime, gpuCapacityScale,
                                                result.status, physics.m_gpuHost->device.GetCapabilities(),
                                                nextSubsteps, !admission.recordConstraints)
                         : std::nullopt;
    if (canRetry && ccdFailure && !nextScale && !admission.conservativeCcd && !admission.recordConstraints) {
        // Only a verified rollback can replay inputs. Keep the last layout that
        // actually fit on this device and cap motion at a certified contact time.
        nextSubsteps = admission.collisionSteps;
        nextScale = gpuCapacityScale;
        admission.conservativeCcd = true;
        INXLOG_WARN("World ", id.worldId, " CCD retries exhausted at Fixed ", attemptStart + result.completedTicks,
                    ", retrying this tick with conservative advancement (", nextSubsteps, " collision steps)");
    }
    if (nextScale || (result.status == 0 && admission.remainingTicks != 0)) {
        if (result.completedTicks != 0) {
            admission.commands.clear();
            admission.jointEdits.clear();
            if (const auto &job = admission.renderJob)
                admission.renderJob = std::make_shared<PhysicsGpuRenderJob>(
                    PhysicsGpuRenderJob{job->snapshot, job->keys, job->bodyIdentityRevision});
        }
        if (nextScale) {
            // Shared results release each member's lease independently; only this
            // admission retains the immutable rows needed by its replacement.
            if (admission.batch->runtime == nativeRuntime && !proposedSetup) {
                admission.retryPublication = completed;
                admission.retryState = std::move(retryState);
            }
            if (nextSubsteps != admission.collisionSteps) {
                INXLOG_WARN("World ", id.worldId,
                            result.status == physics::inxphygpu::SceneCcdUnresolvedSweep
                                ? " CCD sweep unresolved at Fixed "
                                : " CCD impact capacity reached at Fixed ",
                            attemptStart + result.completedTicks, ", subdividing this tick into ", nextSubsteps,
                            " collision steps");
                admission.collisionSteps = nextSubsteps;
            }
            gpuCapacityScale = *nextScale;
            nativeNeedsLayout = true;
            admission.capacityRetry = true;
        } else {
            // A refined tick can sit in the middle of a resident window.
            // Resume its untouched suffix at the original collision cadence.
            admission.collisionSteps = admittedSubsteps;
            admission.conservativeCcd = false;
        }
        WithdrawCandidate(*admission.batch, owner.id, nativeRuntime.get());
        admission.batch.reset();
        admission.identity.fixedStepIndex = attemptStart + result.completedTicks;
        admission.fixedTicks =
            admission.collisionSteps == admittedSubsteps && !admission.conservativeCcd ? admission.remainingTicks : 1u;
        physics.m_pendingGpuFixed.push_back(this);
        return true;
    }

    if (result.status != 0) {
        std::string reason;
        if ((result.status & physics::inxphygpu::SceneCcdImpactCapacityExceeded) != 0)
            reason = "inxphygpu CCD exceeded the scene impact capacity";
        else if ((result.status & physics::inxphygpu::SceneCcdUnresolvedSweep) != 0)
            reason = "inxphygpu CCD sweep did not converge";
        else
            reason = "inxphygpu rejected fixed step " + std::to_string(attemptStart + result.completedTicks) +
                     " for world " + std::to_string(id.worldId) + " with device status " +
                     std::to_string(result.status);
        auto error = std::runtime_error(std::move(reason));
        if (completedFixedTicks == 0)
            throw error;
        // The rejected tick rolled back to its starting state. Publish the
        // completed ticks through the normal Scene boundary before failing it.
        deferredFixedFailure = std::make_exception_ptr(error);
    }
    WithdrawCandidate(*admission.batch, owner.id, nativeRuntime.get());
    nativeFixedAdmission.reset();
    return true;
}

void PhysicsDomain::RetireInxPhyGpuFixedAdmission() noexcept
{
    if (nativeFixedAdmission && !nativeFixedAdmission->batch) {
        auto &pending = PhysicsWorld::Instance().m_pendingGpuFixed;
        pending.erase(std::remove(pending.begin(), pending.end(), this), pending.end());
    }
    if (nativeFixedAdmission && nativeFixedAdmission->batch) {
        auto &batch = *nativeFixedAdmission->batch;
        if (batch.completed)
            (void)batch.completed->TakeCapacityState(nativeFixedAdmission->batchRow);
        if (batch.runtime && batch.runtime != nativeRuntime && !batch.runtime->CanRetire())
            retiringFixedCandidate = batch.runtime;
        WithdrawCandidate(batch, owner.id, nativeRuntime.get());
    }
    nativeFixedAdmission.reset();
}

void PhysicsDomain::RetireInxPhyGpuFixed() noexcept
{
    PhysicsWorld::Instance().RemoveQueuedInxPhyGpuTopology(*this);
    RetireInxPhyGpuFixedAdmission();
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
    deferredFixedFailure = {};
    gpuBodyCommands.clear();
    gpuImpulseBatches.clear();
    nextFixedMotion.clear();
    stickyFixedMotion.reset();
    stickyFixedMotionSteps = 0;
    hotTrackedBodies.clear();
    hotTrackedRows.reset();
    hotTrackedSteps = 0;
    freshMotionBodies.clear();
    hotTrackedJoints.clear();
    stickyFixedJointsSteps = 0;
    stickyParticlePrevious.reset();
    stickyParticlePreviousAlt.reset();
    if (stickyParticleEpoch != owner.simulation.simulationEpoch || stickyParticleConsumer.expired() ||
        owner.scenes.active != stickyParticleScene) {
        stickyParticleConsumer.reset();
        stickyParticleScene = nullptr;
        stickyParticleSteps = 0;
    }
    cachedJointMotion.clear();
    if (nativeTopology)
        nativeTopology->Withdraw(*this);
    publishTopologyAfterFixed = false;
    if (nativeRuntime) {
        nativeRuntime->WithdrawWorld(owner.id);
        if (nativeRuntime.use_count() == 1)
            nativeRuntime->Retire();
    }
    nativeEdit.reset();
    nativeSetup.reset();
    proposedSetup.reset();
    nativeNeedsLayout = true;
    nativeFixedPublication.reset();
    restoredJointPublication.reset();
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
    runtime.RethrowFailure();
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
    runtime.RethrowFailure();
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
    const bool numerical = !domain.gpuBodyCommands.empty() || !domain.gpuImpulseBatches.empty() || !joints.empty();
    auto render = CaptureGpuRenderJob(domain, numerical);
    if (numerical || render) {
        auto &request =
            pending.emplace_back(PhysicsGpuSceneEdit{&domain, {}, std::move(joints), {}, std::move(render)});
        request.commands.swap(domain.gpuBodyCommands);
        request.deviceImpulses.swap(domain.gpuImpulseBatches);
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
        std::vector<InxPhyGpuSceneImpulseBatch> deviceImpulses;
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
            groups.push_back({std::move(batch), {}, {}, {}, {}});
        }
        auto &group = groups[index->second];
        const bool numerical = !request.commands.empty() || !request.joints.empty() || !request.deviceImpulses.empty();
        if (request.render) {
            const auto identity = domain.nativeFixedPublication->WorldState(domain.owner.id).identity;
            group.consumers.push_back({&domain, request.render, identity});
        }
        group.commands.insert(group.commands.end(), std::make_move_iterator(request.commands.begin()),
                              std::make_move_iterator(request.commands.end()));
        group.joints.insert(group.joints.end(), std::make_move_iterator(request.joints.begin()),
                            std::make_move_iterator(request.joints.end()));
        group.deviceImpulses.insert(group.deviceImpulses.end(), std::make_move_iterator(request.deviceImpulses.begin()),
                                    std::make_move_iterator(request.deviceImpulses.end()));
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
                auto prepared =
                    rhi::PrepareComputeBatch(*m_gpuHost, std::move(output.uploads), std::move(output.dispatches));
                auto seal = std::move(output.seal);
                return GpuSceneRuntime::PublicationWork{prepared, [seal = std::move(seal), prepared] {
                                                            if (seal)
                                                                seal(prepared->GetSubmission());
                                                        }};
            };
        }
        auto &batch = *group.batch;
        batch.begin = [runtime = batch.runtime.get(), commands = std::move(group.commands),
                       joints = std::move(group.joints), deviceImpulses = std::move(group.deviceImpulses),
                       render = std::move(render)]() mutable {
            runtime->BeginEdits(commands, joints, std::move(render), deviceImpulses);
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
        runtime.RethrowFailure();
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

void PhysicsWorld::ApplyDeviceImpulses(const std::vector<Rigidbody *> &rigidbodies,
                                       const std::shared_ptr<rhi::ComputeBuffer> &packedImpulses, size_t byteOffset,
                                       const uint32_t *expectedBodyIds, const uint64_t *expectedShapeRevisions)
{
    RequireOwnerThread();
    if (!packedImpulses)
        throw std::invalid_argument("Impulse GPU buffer must not be null");
    const size_t count = rigidbodies.size();
    const uint64_t requiredBytes = static_cast<uint64_t>(count) * 6u * sizeof(float);
    if ((byteOffset % sizeof(float)) != 0 || packedImpulses->GetByteSize() < byteOffset ||
        (packedImpulses->GetByteSize() - byteOffset) < requiredBytes)
        throw std::invalid_argument("Packed impulse GPU buffer lacks sufficient float32[6] capacity");
    if (count == 0)
        return;

    const auto fields = expectedShapeRevisions ? PhysicsStateFields::ShapeRevision : PhysicsStateFields::None;
    const auto stateBatch = GatherRigidbodyStates(rigidbodies, fields, false, true);
    for (size_t row = 0; row < count; ++row) {
        const auto &state = stateBatch.states[row];
        if (expectedBodyIds && state.bodyId != expectedBodyIds[row])
            throw std::invalid_argument("Rigidbody feedback body identity has changed");
        if (expectedShapeRevisions && state.shapeRevision != expectedShapeRevisions[row])
            throw std::invalid_argument("Rigidbody feedback shape has changed");
    }

    size_t row = 0;
    while (row < count) {
        auto &domain = DomainForComponent(*rigidbodies[row]);
        const size_t runStart = row;
        while (row < count && &DomainForComponent(*rigidbodies[row]) == &domain)
            ++row;
        const size_t runCount = row - runStart;
        const uint64_t runByteOffset =
            static_cast<uint64_t>(byteOffset) + static_cast<uint64_t>(runStart) * 6u * sizeof(float);
        const uint64_t runByteSize = static_cast<uint64_t>(runCount) * 6u * sizeof(float);
        if (domain.UsesGpu() && m_gpuHost && packedImpulses->GetHost().SharesServicesWith(*m_gpuHost)) {
            std::vector<uint32_t> bodyIds;
            std::vector<uint32_t> sourceOffsets;
            std::unordered_set<uint32_t> seenInBatch;
            bodyIds.reserve(runCount);
            sourceOffsets.reserve(runCount);
            bool anyQueued = false;
            const uint32_t baseFloatOffset = static_cast<uint32_t>(byteOffset / sizeof(float));
            const auto flushSubBatch = [&]() {
                if (bodyIds.empty())
                    return;
                domain.gpuImpulseBatches.push_back({domain.owner.id,
                                                    0u,
                                                    std::move(bodyIds),
                                                    std::move(sourceOffsets),
                                                    {packedImpulses, runByteOffset, runByteOffset + runByteSize}});
                bodyIds.clear();
                sourceOffsets.clear();
                seenInBatch.clear();
                anyQueued = true;
            };
            for (size_t i = runStart; i < row; ++i) {
                if (rigidbodies[i]->IsKinematic())
                    continue;
                const uint32_t bodyId = rigidbodies[i]->GetBodyId();
                if (!seenInBatch.insert(bodyId).second) {
                    flushSubBatch();
                    seenInBatch.insert(bodyId);
                }
                bodyIds.push_back(bodyId);
                sourceOffsets.push_back(baseFloatOffset + static_cast<uint32_t>(i * 6u));
            }
            flushSubBatch();
            if (anyQueued)
                domain.RequestInxPhyGpuAuthorPresentation();
        } else {
            const auto values =
                rhi::ReadComputeBatch(packedImpulses->GetHost(), {{packedImpulses, runByteOffset, runByteSize}});
            const auto *floats = reinterpret_cast<const float *>(values[0].data());
            for (size_t i = 0; i < runCount; ++i) {
                const size_t off = i * 6;
                for (size_t c = 0; c < 6; ++c)
                    if (!std::isfinite(floats[off + c]))
                        throw std::invalid_argument("Impulse buffers must contain finite values");
                const glm::vec3 impulse(floats[off], floats[off + 1], floats[off + 2]);
                const glm::vec3 torque(floats[off + 3], floats[off + 4], floats[off + 5]);
                if (impulse != glm::vec3(0.0f))
                    rigidbodies[runStart + i]->AddForce(impulse, ForceMode::Impulse);
                if (torque != glm::vec3(0.0f))
                    rigidbodies[runStart + i]->AddTorque(torque, ForceMode::Impulse);
            }
        }
    }
}

namespace
{
void AppendCoalescedCopy(std::vector<rhi::ComputeBufferCopy> &copies, const std::shared_ptr<rhi::ComputeBuffer> &src,
                         uint64_t srcOffset, const std::shared_ptr<rhi::ComputeBuffer> &dst, uint64_t dstOffset,
                         uint64_t byteSize)
{
    if (byteSize == 0)
        return;
    if (!copies.empty()) {
        auto &prev = copies.back();
        if (prev.source == src && prev.destination == dst &&
            prev.region.sourceOffset + prev.region.byteSize == srcOffset &&
            prev.region.destinationOffset + prev.region.byteSize == dstOffset) {
            prev.region.byteSize += byteSize;
            return;
        }
    }
    copies.push_back({src, dst, {srcOffset, dstOffset, byteSize}});
}
} // namespace

std::vector<PhysicsWorld::ArticulationSpanInfo>
PhysicsWorld::ResolveArticulationSpans(const std::vector<ArticulationBody *> &links)
{
    RequireOwnerThread();
    std::vector<ArticulationSpanInfo> spans;
    spans.reserve(links.size());
    const uint32_t substeps = static_cast<uint32_t>(std::max(1, EngineConfig::Get().physicsCollisionSteps));
    for (ArticulationBody *link : links) {
        if (!link || link->IsDestroyed() || link->IsBeingDestroyed() || !link->IsEnabled() || !link->GetGameObject() ||
            !link->GetGameObject()->IsActiveInHierarchy())
            throw std::invalid_argument("Articulation query requires live active ArticulationBody components");
        auto &domain = DomainForComponent(*link);
        if (!domain.UsesGpu())
            throw std::logic_error("Generalized-coordinate ArticulationBody requires PhysicsBackend.GPU");
        FlushAuthoring(domain);
        CompleteDomainStep(domain);
        if (!EnsureStaticBoundaries(domain) || !PrepareInxPhyGpuTopology(domain, substeps, true) ||
            !AdvanceInxPhyGpuEdit(domain, true) || !domain.nativeRuntime || !domain.nativeSetup)
            throw std::runtime_error("Articulation GPU scene runtime is not ready");

        const uint32_t bodyId = link->GetBodyId();
        const auto &regBodies = domain.nativeSetup->world.bodies;
        const auto &model = *domain.nativeSetup->model;
        size_t actorIdx = regBodies.size();
        for (size_t i = 0; i < regBodies.size(); ++i) {
            if (regBodies[i].bodyId == bodyId) {
                actorIdx = i;
                break;
            }
        }
        if (actorIdx >= model.bodies.size())
            throw std::runtime_error("ArticulationBody is not registered in the active GPU physics model");
        const auto &binding = model.bodies[actorIdx];
        const auto &modelBody = model.model.bodies[binding.bodyRow];
        uint32_t qposCount = 0u;
        for (uint32_t j = 0; j < modelBody.hierarchy[2]; ++j) {
            const auto jType = static_cast<physics::inxphygpu::ModelJointType>(
                model.model.joints[modelBody.hierarchy[1] + j].indices[0]);
            if (jType == physics::inxphygpu::ModelJointType::Free)
                qposCount += 7u;
            else if (jType == physics::inxphygpu::ModelJointType::Ball)
                qposCount += 4u;
            else
                qposCount += 1u;
        }
        const uint32_t qvelCount = modelBody.dofs[1];
        auto *runtime = domain.nativeRuntime.get();
        const uint32_t worldRow = runtime->EnrolledRow(domain.owner.id);
        const auto dims = runtime->Step().Dimensions().state;
        spans.push_back({runtime, worldRow, dims[0], dims[1],
                         binding.position == physics::inxphygpu::NoModelIndex ? 0u : binding.position, qposCount,
                         binding.velocity == physics::inxphygpu::NoModelIndex ? 0u : binding.velocity, qvelCount});
    }
    return spans;
}

std::pair<uint64_t, uint64_t>
PhysicsWorld::GetArticulationGeneralizedCounts(const std::vector<ArticulationBody *> &links)
{
    const auto spans = ResolveArticulationSpans(links);
    uint64_t totalQpos = 0, totalQvel = 0;
    for (const auto &s : spans) {
        totalQpos += s.qposCount;
        totalQvel += s.qvelCount;
    }
    return {totalQpos, totalQvel};
}

std::pair<std::vector<float>, std::vector<float>>
PhysicsWorld::ReadArticulationGeneralizedStates(const std::vector<ArticulationBody *> &links)
{
    const auto spans = ResolveArticulationSpans(links);
    uint64_t totalQpos = 0, totalQvel = 0;
    for (const auto &s : spans) {
        totalQpos += s.qposCount;
        totalQvel += s.qvelCount;
    }
    std::vector<float> qpos(totalQpos, 0.0f);
    std::vector<float> qvel(totalQvel, 0.0f);
    if (spans.empty() || !m_gpuHost)
        return {std::move(qpos), std::move(qvel)};

    std::vector<rhi::ComputeBufferRead> reads;
    reads.reserve(spans.size() * 2u);
    for (const auto &s : spans) {
        if (s.qposCount != 0) {
            const uint64_t off = (uint64_t{s.worldRow} * s.nqWorld + s.qposOffset) * sizeof(float);
            reads.push_back({s.runtime->Step().Positions(), off, uint64_t{s.qposCount} * sizeof(float)});
        }
        if (s.qvelCount != 0) {
            const uint64_t off = (uint64_t{s.worldRow} * s.nvWorld + s.qvelOffset) * sizeof(float);
            reads.push_back({s.runtime->Step().Velocities(), off, uint64_t{s.qvelCount} * sizeof(float)});
        }
    }
    if (reads.empty())
        return {std::move(qpos), std::move(qvel)};

    const auto raw = rhi::ReadComputeBatch(*m_gpuHost, reads);
    size_t readIdx = 0;
    size_t qpCursor = 0, qvCursor = 0;
    for (const auto &s : spans) {
        if (s.qposCount != 0) {
            std::memcpy(qpos.data() + qpCursor, raw[readIdx++].data(), s.qposCount * sizeof(float));
            qpCursor += s.qposCount;
        }
        if (s.qvelCount != 0) {
            std::memcpy(qvel.data() + qvCursor, raw[readIdx++].data(), s.qvelCount * sizeof(float));
            qvCursor += s.qvelCount;
        }
    }
    return {std::move(qpos), std::move(qvel)};
}

void PhysicsWorld::WriteArticulationGeneralizedStateBuffers(const std::vector<ArticulationBody *> &links,
                                                            const std::shared_ptr<rhi::ComputeBuffer> &qposOut,
                                                            size_t qposByteOffset,
                                                            const std::shared_ptr<rhi::ComputeBuffer> &qvelOut,
                                                            size_t qvelByteOffset)
{
    const auto spans = ResolveArticulationSpans(links);
    uint64_t totalQpos = 0, totalQvel = 0;
    for (const auto &s : spans) {
        totalQpos += s.qposCount;
        totalQvel += s.qvelCount;
    }
    if (qposOut) {
        const uint64_t req = totalQpos * sizeof(float);
        if ((qposByteOffset % sizeof(float)) != 0 || qposOut->GetByteSize() < qposByteOffset + req)
            throw std::invalid_argument("GPU qpos output buffer lacks sufficient float32 capacity");
    }
    if (qvelOut) {
        const uint64_t req = totalQvel * sizeof(float);
        if ((qvelByteOffset % sizeof(float)) != 0 || qvelOut->GetByteSize() < qvelByteOffset + req)
            throw std::invalid_argument("GPU qvel output buffer lacks sufficient float32 capacity");
    }
    if (!m_gpuHost || (!qposOut && !qvelOut))
        return;

    std::vector<rhi::ComputeBufferCopy> copies;
    uint64_t qpDst = qposByteOffset;
    uint64_t qvDst = qvelByteOffset;
    for (const auto &s : spans) {
        if (qposOut && s.qposCount != 0) {
            const uint64_t srcOff = (uint64_t{s.worldRow} * s.nqWorld + s.qposOffset) * sizeof(float);
            const uint64_t bytes = uint64_t{s.qposCount} * sizeof(float);
            AppendCoalescedCopy(copies, s.runtime->Step().Positions(), srcOff, qposOut, qpDst, bytes);
            qpDst += bytes;
        }
        if (qvelOut && s.qvelCount != 0) {
            const uint64_t srcOff = (uint64_t{s.worldRow} * s.nvWorld + s.qvelOffset) * sizeof(float);
            const uint64_t bytes = uint64_t{s.qvelCount} * sizeof(float);
            AppendCoalescedCopy(copies, s.runtime->Step().Velocities(), srcOff, qvelOut, qvDst, bytes);
            qvDst += bytes;
        }
    }
    if (copies.empty())
        return;
    auto batch = rhi::PrepareComputeBatch(*m_gpuHost, {}, {}, {}, std::move(copies));
    batch->Submit();
}

void PhysicsWorld::ApplyArticulationGeneralizedForceBuffer(const std::vector<ArticulationBody *> &links,
                                                           const std::shared_ptr<rhi::ComputeBuffer> &qfrcIn,
                                                           size_t byteOffset)
{
    if (!qfrcIn)
        throw std::invalid_argument("Articulation force GPU buffer must not be null");
    const auto spans = ResolveArticulationSpans(links);
    uint64_t totalQvel = 0;
    for (const auto &s : spans)
        totalQvel += s.qvelCount;
    const uint64_t req = totalQvel * sizeof(float);
    if ((byteOffset % sizeof(float)) != 0 || qfrcIn->GetByteSize() < byteOffset + req)
        throw std::invalid_argument("Articulation force GPU buffer lacks sufficient float32 capacity");
    if (!m_gpuHost || req == 0)
        return;

    std::vector<rhi::ComputeBufferCopy> copies;
    uint64_t srcOff = byteOffset;
    for (const auto &s : spans) {
        if (s.qvelCount == 0)
            continue;
        const uint64_t dstOff = (uint64_t{s.worldRow} * s.nvWorld + s.qvelOffset) * sizeof(float);
        const uint64_t bytes = uint64_t{s.qvelCount} * sizeof(float);
        AppendCoalescedCopy(copies, qfrcIn, srcOff, s.runtime->Step().AppliedForces(), dstOff, bytes);
        srcOff += bytes;
    }
    if (copies.empty())
        return;
    auto batch = rhi::PrepareComputeBatch(*m_gpuHost, {}, {}, {}, std::move(copies));
    batch->Submit();
}

void PhysicsWorld::ApplyArticulationGeneralizedForcesHost(const std::vector<ArticulationBody *> &links,
                                                          const float *forces, size_t count)
{
    const auto spans = ResolveArticulationSpans(links);
    uint64_t totalQvel = 0;
    for (const auto &s : spans)
        totalQvel += s.qvelCount;
    if (count != totalQvel)
        throw std::invalid_argument("Articulation force array length does not match total generalized DOFs");
    for (size_t i = 0; i < count; ++i)
        if (!std::isfinite(forces[i]))
            throw std::invalid_argument("Articulation generalized forces must contain finite values");
    if (!m_gpuHost || totalQvel == 0)
        return;

    std::vector<rhi::ComputeBufferUpdate> updates;
    size_t srcCursor = 0;
    for (const auto &s : spans) {
        if (s.qvelCount == 0)
            continue;
        const uint64_t dstOff = (uint64_t{s.worldRow} * s.nvWorld + s.qvelOffset) * sizeof(float);
        const size_t bytes = s.qvelCount * sizeof(float);
        std::vector<uint8_t> payload(bytes);
        std::memcpy(payload.data(), forces + srcCursor, bytes);
        updates.push_back({s.runtime->Step().AppliedForces(), dstOff, std::move(payload)});
        srcCursor += s.qvelCount;
    }
    if (updates.empty())
        return;
    auto batch = rhi::PrepareComputeBatch(*m_gpuHost, std::move(updates), {});
    batch->Submit();
}

} // namespace infernux
