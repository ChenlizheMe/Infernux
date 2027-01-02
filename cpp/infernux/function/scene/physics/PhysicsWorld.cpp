// SPDX-FileCopyrightText: 2026 Infernux contributors
// SPDX-License-Identifier: Apache-2.0
//
// PhysicsWorld lifecycle, domain registration, fixed-step scheduling, CPU/GPU render pose
// publication, and O(1) body identity directory.

#include "PhysicsWorldInternal.h"
#include "inxphygpu/InxPhyGpuKernelCache.h"

namespace infernux
{

PhysicsDomain::PhysicsDomain(RuntimeWorld &world) : owner(world), gravity(EngineConfig::Get().physicsGravity)
{
}
PhysicsDomain::~PhysicsDomain() = default;

void PhysicsDomain::MarkGpuPoseDiscontinuity(uint32_t bodyId)
{
    rendering.acceptedKeys.reset();
    rendering.bindings.MarkDiscontinuity(bodyId);
}
namespace
{
// Geometry cooking and mass authoring also run before Play and between engine
// instances. Their Jolt allocation/type lifetime is independent of GPU physics.
class JoltAuthoringRuntime final
{
  public:
    JoltAuthoringRuntime()
    {
#ifndef JPH_DISABLE_CUSTOM_ALLOCATOR
        // An existing allocator family belongs to its upstream owner.
        if (!JPH::Allocate)
            JPH::RegisterDefaultAllocator();
#endif
        if (!JPH::Factory::sInstance) {
            m_ownedFactory = new JPH::Factory();
            JPH::Factory::sInstance = m_ownedFactory;
            JPH::RegisterTypes();
        }
    }
    ~JoltAuthoringRuntime()
    {
        if (m_ownedFactory) {
            if (JPH::Factory::sInstance == m_ownedFactory) {
                JPH::UnregisterTypes();
                JPH::Factory::sInstance = nullptr;
            }
            delete m_ownedFactory;
        }
    }

  private:
    JPH::Factory *m_ownedFactory = nullptr;
};

} // namespace

PhysicsWorld &PhysicsWorld::Instance()
{
    static PhysicsWorld *world = new PhysicsWorld();
    return *world;
}
PhysicsWorld::PhysicsWorld()
{
    static JoltAuthoringRuntime authoring;
}
PhysicsWorld::~PhysicsWorld()
{
    Shutdown();
}
void PhysicsWorld::RequireOwnerThread() const
{
    const auto caller = std::this_thread::get_id();
    if (m_ownerThreadId == std::thread::id{} || m_ownerThreadId == caller)
        return;
    throw std::logic_error("Physics requires its engine owner thread");
}
void PhysicsWorld::BindGpuServices(std::unique_ptr<rhi::ComputeHost> host, FrameWorkOwner *work)
{
    if (m_initialized)
        throw std::logic_error("Bind physics compute services before initializing the world");
    m_gpuHost = std::move(host);
    m_gpuWork = work;
}
void PhysicsWorld::Initialize(bool exportGpuRenderPoses)
{
    if (m_initialized)
        return;
    m_ownerThreadId = std::this_thread::get_id();
    m_exportGpuRenderPoses = exportGpuRenderPoses;
    m_initialized = true;
}
void PhysicsWorld::ConfigureSceneBackend(RuntimeWorld &world, PhysicsBackend backend)
{
    auto &domain = *world.physics;
    if (domain.backend == backend)
        return;
    const WorldExecutionScope scope(&world);
    if (domain.cpuScene || domain.nativeRuntime || domain.nativeTopology || !domain.bodyIds.empty())
        CancelPendingStep();
    domain.nativeTopology.reset();
    domain.nativeRuntime.reset();
    domain.backend = backend;
    if (m_initialized && !domain.recreateActors.empty())
        RegisterDomain(domain);
}
bool PhysicsDomain::UsesGpu() const noexcept
{
    return backend == PhysicsBackend::GPU;
}
void PhysicsWorld::RegisterDomain(PhysicsDomain &domain)
{
    {
        std::lock_guard lock(m_domainsMutex);
        m_domains.insert(&domain);
    }
    auto &store = *domain.owner.stores.physics;
    for (const auto handle : domain.recreateActors) {
        if (!store.IsValid(handle))
            continue;
        const auto &actor = store.GetActor(handle);
        if (!actor.sceneSuspended && actor.bodyId == UINT32_MAX)
            store.QueueBodyCreation(handle);
    }
    domain.recreateActors.clear();
}
void PhysicsWorld::EnsureCpuReady(PhysicsDomain &domain)
{
    RequireOwnerThread();
    RequireHealthyStep(domain);
    if (!m_initialized || domain.retiring || domain.UsesGpu())
        throw std::logic_error("CPU physics requires a live CPU physics scene");
    {
        std::lock_guard lock(m_domainsMutex);
        if (!m_cpuServices)
            m_cpuServices = std::make_unique<CpuServices>(EngineConfig::Get());
    }
    if (!domain.cpuScene) {
        auto scene = std::make_shared<JoltCpuScene>(EngineConfig::Get(), m_cpuServices->layers,
                                                    m_cpuServices->broadphaseFilter, m_cpuServices->pairFilter);
        auto control = std::make_unique<JoltCpuControl>(*scene);
        scene->SetIgnoredPairs(CaptureColliderPairs(domain));
        domain.cpuScene = std::move(scene);
        domain.cpuControl = std::move(control);
    }
    RegisterDomain(domain);
}
PhysicsWorld::GpuPublicationReader &PhysicsWorld::EnsureGpuPublicationReader()
{
    if (!m_gpuWork || !m_gpuHost)
        throw std::runtime_error("GPU physics requires engine compute services");
    if (!m_gpuPublicationReader)
        m_gpuPublicationReader = std::make_unique<GpuPublicationReader>(*m_gpuWork, *m_gpuHost);
    return *m_gpuPublicationReader;
}
void PhysicsWorld::Shutdown()
{
    std::vector<PhysicsDomain *> domainsSnapshot;
    {
        std::lock_guard lock(m_domainsMutex);
        domainsSnapshot.assign(m_domains.begin(), m_domains.end());
    }
    for (auto *domain : domainsSnapshot) {
        domain->RetireInxPhyGpuFixed();
        domain->nativeTopology.reset();
        domain->nativeRuntime.reset();
        while (!domain->gpuJointAuthors.empty())
            domain->RetireGpuJoint(domain->gpuJointAuthors.begin()->first);
        domain->rendering.bindings.Clear();
        domain->rendering.ready.reset();
        if (auto pose = std::exchange(domain->presentationPoseReads, {}))
            GpuPublicationReader::Cancel(pose->request);
        if (domain->pointerHover)
            GpuPublicationReader::Cancel(domain->pointerHover->request);
        domain->pointerHover.reset();
        GpuPublicationReader::Cancel(domain->participantInitialization);
        domain->contacts.Close();
        domain->cpuContacts.Close();
        RetireRagdolls(*domain);
        RetireCpuJointRoutes(*domain);
        domain->cpuFixedQueryWrite.reset();
        domain->cpuControl.reset();
        domain->cpuScene.reset();
        domain->cpuPublication = {};
        domain->cpuFixedAdmitted = false;
        domain->requestedMotion.clear();
    }
    for (auto &chunkSlot : m_bodyChunks) {
        if (auto *chunk = chunkSlot.exchange(nullptr, std::memory_order_acq_rel))
            delete chunk;
    }
    {
        std::unique_lock overflowLock(m_overflowBodyMutex);
        m_overflowBodies.clear();
    }
    for (auto *domain : domainsSnapshot) {
        domain->bodyActors.clear();
        domain->bodyIds.clear();
        domain->pendingStatic.clear();
        domain->pendingStaticMoves.clear();
        domain->admittedStaticMoves.clear();
        domain->recreateActors.clear();
        domain->rendering.acceptedKeys.reset();
    }
    m_gpuRenderProgram.reset();
    m_gpuPairQuery.reset();
    m_gpuPublicationReader.reset();
    m_cpuServices.reset();
    {
        std::lock_guard lock(m_domainsMutex);
        m_domains.clear();
    }
    m_runningGpuBatches.clear();
    m_startupGpuArchive.reset();
    m_startupGpuPrograms = {};
    if (m_gpuHost)
        physics::inxphygpu::InxPhyGpuKernelCache::Clear(*m_gpuHost);
    m_gpuHost.reset();
    m_gpuWork = nullptr;
    m_initialized = false;
    m_ownerThreadId = {};
}
size_t PhysicsWorld::GetBodyCount() const
{
    auto &domain = CurrentDomain();
    return domain.bodyIds.size();
}
glm::vec3 PhysicsWorld::GetGravity() const
{
    auto &domain = CurrentDomain();
    return domain.gravity;
}
void PhysicsWorld::SetGravity(const glm::vec3 &v)
{
    auto &domain = CurrentDomain();
    if (!Finite(v))
        throw std::invalid_argument("Gravity must be finite");
    domain.gravity = v;
}
uint32_t PhysicsWorld::GetDefaultQueryLayerMask()
{
    return EngineConfig::Get().defaultQueryLayerMask;
}
PhysicsContactPublication::Policy PhysicsWorld::CaptureContactPolicy(const PhysicsDomain &domain) const
{
    PhysicsContactPublication::Policy policy{
        domain.contactEventStreamEnabled, domain.contactIncludeTriggers, domain.contactImpulseStreamEnabled, {}};
    const auto &store = *domain.owner.stores.physics;
    std::vector<uint32_t> bodies;
    const auto addActor = [&](PhysicsActorHandle handle) {
        if (!store.IsValid(handle))
            return;
        const auto id = store.GetActor(handle).bodyId;
        if (domain.bodyIds.find(id) != domain.bodyIds.end())
            bodies.push_back(id);
    };
    const auto collect = [&](Scene &scene) {
        for (const auto handle : scene.GetContactCallbackObjects()) {
            const auto *object = scene.ResolveGameObject(handle);
            if (!object || !object->IsActiveInHierarchy())
                continue;
            // An object receives contacts from its own actor and from any
            // collider it contributes to a parent Rigidbody's compound.
            addActor(store.FindActor(object));
            for (const auto &component : object->GetAllComponents())
                if (const auto *collider = dynamic_cast<const Collider *>(component.get()))
                    addActor(store.GetCollider(collider->GetECSHandle()).actorHandle);
        }
    };
    for (const auto &scene : domain.owner.scenes.loaded)
        if (scene)
            collect(*scene);
    if (domain.owner.scenes.persistent)
        collect(*domain.owner.scenes.persistent);

    std::sort(bodies.begin(), bodies.end());
    bodies.erase(std::unique(bodies.begin(), bodies.end()), bodies.end());
    policy.ReserveSurfaces(bodies.size());
    for (const auto id : bodies)
        policy.CaptureActor(domain.owner, store.GetActor(FindBodyRegistration(id)->actor));
    policy.EnsureSorted();
    return policy;
}

bool PhysicsWorld::TryBeginFixed(PhysicsDomain &domain, bool synchronous)
{
    if (!EnsureStaticBoundaries(domain))
        return false;
    if (domain.UsesGpu()) {
        if (!AdvanceInxPhyGpuEdit(domain, synchronous) || !PollInxPhyGpuTopology(domain, synchronous))
            return false;
        if (NeedsInxPhyGpuTopology(domain, domain.admittedSubsteps) && !StageInxPhyGpuSetup(domain))
            return false;
        QueueStaticFixedMoves(domain);
        domain.BeginInxPhyGpuFixed({domain.owner.id, domain.stepEpoch, domain.stepIndex}, domain.AdmittedFixedInputs());
        SealStaticFixedMoves(domain);
        return true;
    }
    PrepareCpuFixed(domain);
    if (domain.cpuFixedAdmitted)
        SolveCpuFixed(domain);
    return true;
}

void PhysicsWorld::PrepareCpuFixed(PhysicsDomain &domain)
{
    domain.lastStepInitialization = {};
    domain.lastStepSubmission = {};
    domain.cpuParticipants.clear();
    if (!domain.participants.empty()) {
        if (!ServiceParticipantPreparation())
            throw std::runtime_error("CPU physics participant initialization is still pending");
        FreezeParticipantOutputs(domain);
        for (const auto &reference : domain.participants)
            if (auto participant = reference.lock(); participant && participant->IsActive())
                domain.cpuParticipants.emplace_back(participant, participant->CapturePrefix());
    }
    QueueStaticFixedMoves(domain);
    domain.admittedContactPolicy = CaptureContactPolicy(domain);
    SealStaticFixedMoves(domain);
    domain.cpuFixedAdmitted = bool(domain.cpuControl);
    if (domain.cpuFixedAdmitted) {
        domain.cpuFixedQueryWrite.emplace(domain.cpuScene->QueryMutex());
        domain.cpuControl->SealFixed();
        domain.cpuControl->ApplyFixed([this](uint32_t, const auto &ids) { RetireCpuJointRoutes(ids); });
        auto &system = domain.cpuScene->System();
        system.SetGravity(domain.admittedGravity);
        system.SetPhysicsSettings(domain.admittedCpuSettings);
        domain.cpuScene->SetIgnoredPairs(CaptureColliderPairs(domain));
    } else {
        const auto nowNs = static_cast<uint64_t>(
            std::chrono::duration_cast<std::chrono::nanoseconds>(std::chrono::steady_clock::now().time_since_epoch())
                .count());
        domain.lastStepSubmitNs = domain.lastStepCompleteNs = nowNs;
        domain.lastStepDeviceNs = 0;
    }
}

void PhysicsWorld::SolveCpuFixed(PhysicsDomain &domain)
{
    const ContactStreamIdentity identity{domain.owner.id, domain.stepEpoch, domain.stepIndex};
    const auto nowNs = [] {
        return static_cast<uint64_t>(
            std::chrono::duration_cast<std::chrono::nanoseconds>(std::chrono::steady_clock::now().time_since_epoch())
                .count());
    };
    domain.lastStepSubmitNs = nowNs();
    auto &constraints = domain.cpuScene->Constraints();
    constraints.BeginReactionStep();
    const float substepDt = domain.admittedDeltaTime / static_cast<float>(domain.admittedSubsteps);
    const auto stage = [&](PhysicsParticipantStage phase, uint32_t substep, float duration) {
        const PhysicsParticipantStageInputs inputs{
            {duration, domain.admittedDeltaTime}, substep, domain.admittedSubsteps, 0, 1};
        for (const auto &[participant, prefix] : domain.cpuParticipants)
            participant->ExecuteCpuStage(phase, inputs, prefix);
    };
    std::optional<JoltCpuScene::StepListenerScope> beforeSubstep;
    std::function<void(uint32_t)> afterSubstep;
    if (constraints.HasReactionCapture() || !domain.cpuParticipants.empty())
        afterSubstep = [&, substepDt](uint32_t substep) {
            const WorldExecutionScope scope(&domain.owner);
            try {
                if (beforeSubstep)
                    beforeSubstep->RethrowIfFailed();
                if (constraints.HasReactionCapture())
                    constraints.CaptureReactionSubstep(substepDt, substep);
                stage(PhysicsParticipantStage::Accept, substep, substepDt);
            } catch (...) {
                if (beforeSubstep)
                    beforeSubstep->RetainFailure(std::current_exception());
                throw;
            }
        };
    try {
        struct RigidExchange
        {
            const std::vector<uint32_t> *bodyIds;
            PhysicsParticipant::CpuRigidExchangeBuffers buffers;
        };
        std::vector<RigidExchange> exchanges;
        constexpr auto beforeStages = PhysicsParticipantStageBit(PhysicsParticipantStage::Predict) |
                                      PhysicsParticipantStageBit(PhysicsParticipantStage::Prepare) |
                                      PhysicsParticipantStageBit(PhysicsParticipantStage::Exchange);
        bool needsListener = false;
        for (const auto &[participant, prefix] : domain.cpuParticipants) {
            // Predict also installs the captured controls once, even when the
            // participant has only an Accept recipe.
            needsListener |= (prefix.stages & beforeStages) != 0 || !prefix.controls.empty();
            if (!prefix.rigidBodyIds.empty() &&
                (prefix.stages & PhysicsParticipantStageBit(PhysicsParticipantStage::Exchange)))
                exchanges.push_back({&prefix.rigidBodyIds, participant->GetCpuRigidExchangeBuffers()});
        }
        if (needsListener)
            beforeSubstep.emplace(*domain.cpuScene, [&](uint32_t substep, float duration) {
                const WorldExecutionScope scope(&domain.owner);
                stage(PhysicsParticipantStage::Predict, substep, duration);
                for (const auto &exchange : exchanges)
                    domain.cpuScene->CaptureParticipantMotion(*exchange.bodyIds, exchange.buffers.motion);
                stage(PhysicsParticipantStage::Prepare, substep, duration);
                stage(PhysicsParticipantStage::Exchange, substep, duration);
                // Check every response before any target is changed. The
                // complete-write proof supplies fresh deltas for each call.
                for (const auto &exchange : exchanges)
                    domain.cpuScene->ValidateParticipantImpulses(*exchange.bodyIds, exchange.buffers.impulses);
                for (const auto &exchange : exchanges)
                    domain.cpuScene->ApplyParticipantImpulses(*exchange.bodyIds, exchange.buffers.impulses);
            });
        const auto error = domain.cpuContacts.Step(m_cpuServices->execution, *domain.cpuScene, domain.admittedDeltaTime,
                                                   domain.admittedSubsteps, identity, domain.admittedContactPolicy,
                                                   std::move(afterSubstep));
        if (beforeSubstep)
            beforeSubstep->RethrowIfFailed();
        domain.lastStepCompleteNs = nowNs();
        domain.lastStepDeviceNs = domain.lastStepCompleteNs - domain.lastStepSubmitNs;
        if ((error & JPH::EPhysicsUpdateError::ContinuousMotionDidNotConverge) != JPH::EPhysicsUpdateError::None)
            throw std::runtime_error("CPU continuous collision detection failed to converge");
        if (error != JPH::EPhysicsUpdateError::None)
            throw std::runtime_error("CPU physics exceeded its configured native capacity");
    } catch (...) {
        constraints.DiscardReactionStep();
        throw;
    }
}

void PhysicsWorld::FinishFixed(PhysicsDomain &domain)
{
    const ContactStreamIdentity identity{domain.owner.id, domain.stepEpoch, domain.stepIndex};
    const auto substeps = domain.admittedSubsteps;
    if (domain.cpuFixedAdmitted)
        domain.cpuContacts.ValidateCompleted(identity, substeps);
    AcceptStaticFixedMoves(domain);
    if (domain.admittedContactPolicy.Requested()) {
        domain.contacts.Publish(identity, domain.admittedContactPolicy, substeps, [&](uint32_t substep) {
            return domain.cpuFixedAdmitted ? domain.cpuContacts.TakeFrame(substep) : PhysicsContactPublication::Frame{};
        });
    } else {
        domain.contacts.PublishEmpty(identity);
    }
    if (domain.cpuFixedAdmitted) {
        domain.cpuContacts.AcceptCompleted();
        domain.cpuControl->PublishApplied();
        domain.AcceptJointReactions(domain.cpuScene->Constraints().TakeReactionResults());
        domain.cpuPublication = identity;
        CaptureCpuPoses(domain, true);
    }
    domain.queryGeneration.fetch_add(1, std::memory_order_release);
    for (const auto &[participant, prefix] : domain.cpuParticipants)
        participant->AcceptControls(prefix.controls);
    domain.cpuParticipants.clear();
    domain.requestedMotion.clear();
    domain.stepCompleted = true;
}
void PhysicsWorld::CaptureCpuPoses(PhysicsDomain &domain, bool fixed) const
{
    static thread_local std::vector<JoltCpuScene::PoseUpdate> updates;
    domain.cpuScene->TakePoseUpdates(updates);
    for (const auto &update : updates) {
        const auto *entry = FindBodyRegistration(update.pose.bodyId);
        if (!entry || entry->backend != Backend::Cpu)
            continue;
        const PhysicsDomain::CpuPose pose{update.pose, entry->actor, entry->rigidbody, update.sleeping, fixed};
        auto &index = entry->cpuPoseIndex;
        if (index < domain.cpuPoses.size() && domain.cpuPoses[index].pose.bodyId == update.pose.bodyId) {
            domain.cpuPoses[index] = pose;
        } else {
            index = domain.cpuPoses.size();
            domain.cpuPoses.push_back(pose);
        }
    }
}

Rigidbody *PhysicsWorld::FindCpuPoseBody(const PhysicsDomain &domain, uint32_t id) const
{
    const auto *entry = FindBodyRegistration(id);
    if (!entry || entry->backend != Backend::Cpu)
        return nullptr;
    return ResolveCpuPoseBody(domain, id, entry->actor, entry->rigidbody);
}

Rigidbody *PhysicsWorld::ResolveCpuPoseBody(const PhysicsDomain &domain, uint32_t id, PhysicsActorHandle actorHandle,
                                            PhysicsECSStore::RigidbodyHandle rigidbodyHandle) const
{
    const auto &store = *domain.owner.stores.physics;
    if (!store.IsValid(actorHandle))
        return nullptr;
    const auto &actor = store.GetActor(actorHandle);
    const auto *owner = actor.owner;
    auto *body = actor.rigidbody;
    if (actor.bodyId != id || actor.runtimeWorld != &domain.owner || actor.sceneSuspended || !owner ||
        owner->IsDestroying() || !owner->IsActiveInHierarchy() || !body || !body->IsEnabled() ||
        body->IsBeingDestroyed() || body->IsDestroyed() || body->GetECSHandle() != rigidbodyHandle)
        return nullptr;
    return body;
}

void PhysicsWorld::RebaseCpuPoseDescendants(const GameObject &parent) const
{
    const auto &domain = CurrentDomain();
    if (!domain.cpuScene)
        return;
    auto &store = *domain.owner.stores.physics;
    const auto rebase = [&](auto &&self, const GameObject &object) -> void {
        const auto handle = store.FindActor(&object);
        if (store.IsValid(handle))
            if (auto *body = FindCpuPoseBody(domain, store.GetActor(handle).bodyId))
                body->RebaseCpuPhysicsPose();
        for (const auto &child : object.GetChildren())
            self(self, *child);
    };
    for (const auto &child : parent.GetChildren())
        rebase(rebase, *child);
}

void PhysicsWorld::InvalidateBodyInterpolation(uint32_t bodyId) const
{
    DomainForBody(bodyId).publishedCpuInterpolationAlpha.reset();
}

PhysicsPosePublication PhysicsWorld::PublishCpuPoses(PhysicsDomain &domain, float alpha) const
{
    const bool advanceInterpolation = domain.publishedCpuInterpolationAlpha != alpha;
    if (domain.cpuPoses.empty() && (domain.cpuInterpolated.empty() || !advanceInterpolation))
        return {};

    auto &store = *domain.owner.stores.physics;
    TransformECSStore::PhysicsPoseReadScope publishing(*domain.owner.stores.transforms);
    using PoseTarget = PhysicsDomain::CpuPoseTarget;
    // Depth buckets persist across publications so a large root-only scene
    // reuses their capacity instead of reallocating every Fixed.
    auto &byDepth = domain.cpuPoseLevels;
    for (auto &level : byDepth)
        level.clear();
    if (byDepth.empty())
        byDepth.resize(1);
    PhysicsPosePublication publication;
    const auto collect = [&](PoseTarget target) {
        size_t depth = 0;
        for (auto *parent = target.body->GetGameObject()->GetParent(); parent; parent = parent->GetParent())
            ++depth;
        if (byDepth.size() <= depth)
            byDepth.resize(depth + 1);
        byDepth[depth].push_back(target);
    };
    const auto pending = [&](uint32_t id) -> const PhysicsDomain::CpuPose * {
        const auto index = domain.bodyActors.at(id).cpuPoseIndex;
        return index < domain.cpuPoses.size() && domain.cpuPoses[index].pose.bodyId == id ? &domain.cpuPoses[index]
                                                                                          : nullptr;
    };
    GameObject *verifiedStaticParent = nullptr;
    const auto canPublishFlat = [&](GameObject *object) {
        if (!object || !object->GetChildren().empty())
            return false;
        GameObject *parent = object->GetParent();
        if (!parent || parent == verifiedStaticParent)
            return true;
        for (GameObject *anc = parent; anc; anc = anc->GetParent()) {
            if (store.IsValid(store.FindActor(anc)))
                return false;
        }
        verifiedStaticParent = parent;
        return true;
    };
    for (const auto &sample : domain.cpuPoses) {
        auto *body = ResolveCpuPoseBody(domain, sample.pose.bodyId, sample.actor, sample.rigidbody);
        if (!body)
            continue;
        GameObject *object = body->GetGameObject();
        if (canPublishFlat(object)) {
            const auto id = sample.pose.bodyId;
            const bool interpolate = body->GetInterpolation() == static_cast<int>(RigidbodyInterpolation::Interpolate);
            ++publication.syncedBodies;
            PhysicsBodyMotionState state;
            state.bodyId = id;
            state.position = sample.pose.position;
            state.rotation = sample.pose.rotation;
            bool moved = body->SyncPhysicsToTransform(state, sample.sleeping, !sample.fixed);
            const bool applyInterpolation = sample.fixed && !sample.sleeping && interpolate;
            if (applyInterpolation) {
                domain.cpuInterpolated.insert(id);
                ++publication.interpolatedBodies;
                moved |= body->ApplyInterpolatedTransform(alpha);
            } else if (!domain.cpuInterpolated.empty()) {
                domain.cpuInterpolated.erase(id);
            }
            publication.changed |= moved;
        } else {
            collect({body, sample.pose.bodyId, &sample});
        }
    }
    if (advanceInterpolation) {
        for (auto it = domain.cpuInterpolated.begin(); it != domain.cpuInterpolated.end();) {
            if (auto *body = FindCpuPoseBody(domain, *it)) {
                if (!pending(*it)) {
                    GameObject *object = body->GetGameObject();
                    if (canPublishFlat(object)) {
                        const bool interpolate =
                            body->GetInterpolation() == static_cast<int>(RigidbodyInterpolation::Interpolate);
                        ++publication.interpolatedBodies;
                        publication.changed |= body->ApplyInterpolatedTransform(alpha);
                        if (!interpolate) {
                            it = domain.cpuInterpolated.erase(it);
                            continue;
                        }
                    } else {
                        collect({body, *it});
                    }
                }
                ++it;
            } else {
                it = domain.cpuInterpolated.erase(it);
            }
        }
    }
    std::unordered_set<uint32_t> coveredTargets;
    const auto apply = [&](auto &&self, GameObject *object, PoseTarget target, bool ancestorMoved) -> void {
        if (ancestorMoved) {
            const auto handle = store.FindActor(object);
            if (store.IsValid(handle)) {
                const auto id = store.GetActor(handle).bodyId;
                if (auto *body = FindCpuPoseBody(domain, id)) {
                    target = {body, id, pending(id)};
                    // Only a scheduled descendant can be encountered again in a later depth bucket.
                    if (target.sample || (advanceInterpolation && domain.cpuInterpolated.count(id)))
                        coveredTargets.insert(id);
                }
            }
        }
        bool moved = false;
        if (auto *body = target.body) {
            const auto id = target.id;
            const bool interpolate = body->GetInterpolation() == static_cast<int>(RigidbodyInterpolation::Interpolate);
            bool applyInterpolation;
            if (const auto *sample = target.sample) {
                ++publication.syncedBodies;
                const auto &pose = sample->pose;
                PhysicsBodyMotionState state;
                state.bodyId = id;
                state.position = pose.position;
                state.rotation = pose.rotation;
                moved = body->SyncPhysicsToTransform(state, sample->sleeping, !sample->fixed);
                applyInterpolation = sample->fixed && !sample->sleeping && interpolate;
                if (applyInterpolation)
                    domain.cpuInterpolated.insert(id);
                else if (!domain.cpuInterpolated.empty())
                    domain.cpuInterpolated.erase(id);
            } else {
                applyInterpolation = advanceInterpolation && domain.cpuInterpolated.count(id) != 0;
            }
            if (applyInterpolation) {
                ++publication.interpolatedBodies;
                moved |= body->ApplyInterpolatedTransform(alpha);
                if (!interpolate)
                    domain.cpuInterpolated.erase(id);
            }
            if (ancestorMoved)
                moved |= body->RebaseCpuPhysicsPose();
        }
        publication.changed |= moved;
        if (ancestorMoved || moved)
            for (const auto &child : object->GetChildren())
                self(self, child.get(), {}, true);
    };
    for (const auto &level : byDepth)
        for (const auto &target : level)
            if (coveredTargets.empty() || !coveredTargets.erase(target.id))
                apply(apply, target.body->GetGameObject(), target, false);
    domain.cpuPoses.clear();
    domain.publishedCpuInterpolationAlpha = alpha;
    return publication;
}

PhysicsPosePublication PhysicsWorld::PublishRenderPoses() const
{
    auto &domain = CurrentDomain();
    RequireOwnerThread();
    if (!m_initialized || domain.retiring || domain.fixedGpuPhase == PhysicsDomain::FixedGpuPhase::Failed)
        return {};
    try {
        auto &rendering = domain.rendering;
        auto &manager = SceneManager::Instance();
        if (!domain.UsesGpu()) {
            const auto publication = PublishCpuPoses(domain, CpuPresentationAlpha(domain));
            if (publication.changed)
                manager.NotifyPhysicsPresentation();
            return publication;
        }
        if (rendering.pendingAsync && !rendering.pendingAsync->pendingAsyncSeal)
            rendering.ready = std::exchange(rendering.pendingAsync, {});
        const auto &job = rendering.ready;
        if (!job)
            return {};
        FrameWorkOwner::Scope publication(*m_gpuWork);
        const bool authorUnchanged = job->keys == CaptureRenderKeys() &&
                                     job->bodyIdentityRevision == domain.bodyIdentityRevision &&
                                     RenderAuthorsCommitted(domain);
        bool reboundTargets = false;
        const bool gpuPublished =
            rendering.bindings.Publish(*job->output, job->numericalGeneration, authorUnchanged, &reboundTargets);
        rendering.acceptedKeys.reset();
        // Record the state after our own publication changes the render revision.
        // In-place RenderPoseBuffer updates advance PoseRevision directly without
        // invalidating CPU transform culling caches across thousands of static bounds.
        if (gpuPublished) {
            manager.NotifyPhysicsPresentation(reboundTargets);
            if (authorUnchanged)
                rendering.acceptedKeys = CaptureRenderKeys();
        }
        rendering.ready.reset();
        return {gpuPublished};
    } catch (...) {
        const_cast<PhysicsWorld *>(this)->FailStep(domain);
        throw;
    }
}

void PhysicsWorld::RequireHealthyStep(PhysicsDomain &domain) const
{
    if (domain.fixedGpuPhase == PhysicsDomain::FixedGpuPhase::Failed)
        throw std::runtime_error("GPU physics step failed; stop the runtime before restarting");
}
void PhysicsWorld::FailStep(PhysicsDomain &domain) noexcept
{
    auto accepted = std::move(domain.nativeFixedPublication);
    domain.RetireInxPhyGpuFixed();
    domain.nativeFixedPublication = std::move(accepted);
    GpuPublicationReader::Cancel(domain.participantInitialization);
    domain.cpuContacts.CancelPending();
    domain.cpuFixedQueryWrite.reset();
    domain.fixedGpuPhase = PhysicsDomain::FixedGpuPhase::Failed;
    domain.stepPending = domain.stepCompleted = domain.solverStarted = false;
}
void PhysicsWorld::RefreshBodySurfaces(PhysicsDomain &domain)
{
    const auto revision = PhysicMaterial::GetSurfaceRevision();
    if (revision == domain.surfaceRevision)
        return;
    auto &store = *domain.owner.stores.physics;
    TransformECSStore::PhysicsPoseReadScope authored(*domain.owner.stores.transforms);
    for (const auto id : domain.bodyIds) {
        auto &actor = store.GetActor(domain.bodyActors.at(id).actor);
        StageActorModel(actor, actor);
    }
    domain.surfaceRevision = revision;
}
std::shared_ptr<PhysicsParticipant>
PhysicsWorld::RegisterParticipant(const Component &component, PhysicsParticipant::Recipes recipes,
                                  PhysicsParticipant::Controls controls, uint32_t count,
                                  const std::vector<Rigidbody *> &rigidbodies,
                                  const PhysicsParticipant::ExchangeStates &exchangeStates)
{
    RequireOwnerThread();
    auto &domain = DomainForComponent(component);
    RequireHealthyStep(domain);
    if (!domain.UsesGpu())
        throw std::invalid_argument("GPU physics participants require a GPU physics scene");
    if (domain.retiring || recipes.empty() || !m_gpuHost ||
        !recipes.begin()->second->GetHost().SharesServicesWith(*m_gpuHost))
        throw std::invalid_argument("Participant requires its live World's engine compute host");
    auto participant = std::make_shared<PhysicsParticipant>(component, std::move(recipes), std::move(controls), count,
                                                            rigidbodies, exchangeStates);
    RegisterDomain(domain);
    domain.participants.push_back(participant);
    return participant;
}
std::shared_ptr<PhysicsParticipant>
PhysicsWorld::RegisterCpuParticipant(const Component &component, PhysicsParticipant::CpuRecipes recipes,
                                     PhysicsParticipant::CpuControls controls, uint32_t count,
                                     const std::vector<Rigidbody *> &rigidbodies,
                                     const PhysicsParticipant::ExchangeStates &exchangeStates)
{
    RequireOwnerThread();
    auto &domain = DomainForComponent(component);
    RequireHealthyStep(domain);
    if (domain.UsesGpu())
        throw std::invalid_argument("CPU physics participants require a CPU physics scene");
    if (domain.retiring)
        throw std::logic_error("CPU physics participant owner is retiring");
    auto participant = std::make_shared<PhysicsParticipant>(component, std::move(recipes), std::move(controls), count,
                                                            rigidbodies, exchangeStates);
    EnsureCpuReady(domain);
    domain.participants.push_back(participant);
    return participant;
}
bool PhysicsWorld::HasActiveParticipants() const
{
    const auto &values = CurrentDomain().participants;
    return std::any_of(values.begin(), values.end(), [](const auto &value) {
        const auto owner = value.lock();
        return owner && owner->IsActive();
    });
}
bool PhysicsWorld::ServiceParticipantPreparation()
{
    RequireOwnerThread();
    auto &domain = CurrentDomain();
    if (domain.retiring || domain.owner.handle->destroyRequested)
        return true;
    RequireHealthyStep(domain);
    if (!domain.UsesGpu()) {
        auto &participants = domain.participants;
        participants.erase(std::remove_if(participants.begin(), participants.end(),
                                          [](const auto &entry) {
                                              const auto owner = entry.lock();
                                              return !owner || owner->IsRetired();
                                          }),
                           participants.end());
        for (const auto &entry : participants)
            if (const auto owner = entry.lock(); owner && !owner->IsReady())
                owner->InitializeCpu();
        return true;
    }
    if (domain.participantInitialization) {
        if (!GpuPublicationReader::Ready(*domain.participantInitialization))
            return false;
        domain.participantInitialization.reset();
    }
    auto &values = domain.participants;
    values.erase(std::remove_if(values.begin(), values.end(),
                                [](const auto &entry) {
                                    const auto owner = entry.lock();
                                    return !owner || owner->IsRetired();
                                }),
                 values.end());
    for (const auto &entry : values) {
        auto owner = entry.lock();
        if (!owner || owner->IsReady())
            continue;
        // The next step captures ready participants once, before its solver starts.
        if (domain.stepPending)
            return false;
        domain.participantInitialization = EnsureGpuPublicationReader().Enqueue(
            {nullptr, [owner = std::move(owner)] { return owner->PrepareInitialize(); }});
        return false;
    }
    if (!values.empty() && !domain.nativeFixedPublication) {
        // Play waits for participants before Start can flush the authoring queues.
        FlushAuthoring(domain);
        const auto substeps = EngineConfig::Get().physicsCollisionSteps;
        if (substeps <= 0)
            throw std::invalid_argument("Physics substeps must be positive");
        // Preparing Worlds are not eligible for ordinary simulation frames.
        // A subsequent readiness poll seals their previously queued topology;
        // its normal FrameWork source then prepares and publishes the state.
        if (domain.nativeTopologyQueued)
            (void)DispatchInxPhyGpuTopologies();
        return EnsureStaticBoundaries(domain) &&
               PrepareInxPhyGpuTopology(domain, static_cast<uint32_t>(substeps), false);
    }
    return true;
}

void PhysicsWorld::ServiceParticipantOutputs()
{
    RequireOwnerThread();
    auto &domain = CurrentDomain();
    if (domain.retiring || domain.owner.handle->destroyRequested)
        return;
    RequireHealthyStep(domain);
    // Observe a previously admitted solver without advancing it from an output reader.
    if (domain.stepPending && !domain.stepCompleted)
        return;
    (void)ServiceParticipantPreparation();
    FreezeParticipantOutputs(domain);
}

void PhysicsWorld::FreezeParticipantOutputs(PhysicsDomain &domain)
{
    const auto &clock = domain.owner.simulation;
    auto epoch = clock.simulationEpoch, step = clock.publishedFixedStepIndex;
    bool fixed = false;
    if (domain.nativeFixedPublication) {
        const auto &publication = domain.nativeFixedPublication->WorldState(domain.owner.id);
        step = publication.identity.fixedStepIndex;
        fixed = domain.nativeFixedPublication->IsFixed();
    } else if (!domain.UsesGpu() && domain.cpuPublication.worldId == domain.owner.id &&
               domain.cpuPublication.simulationEpoch == epoch) {
        step = domain.cpuPublication.fixedStepIndex;
        fixed = step != 0;
    }
    for (const auto &entry : domain.participants)
        if (const auto owner = entry.lock())
            for (const auto &output : owner->FreezeOutputs(epoch, step, fixed)) {
                const std::weak_ptr<PhysicsParticipantOutput> observation = output;
                (void)EnsureGpuPublicationReader().Enqueue({nullptr,
                                                            [owner, observation] {
                                                                const auto output = observation.lock();
                                                                return output ? owner->PrepareOutput(output)
                                                                              : PhysicsGpuWork{};
                                                            }},
                                                           output);
            }
}
bool PhysicsWorld::Step(float dt, PhysicsStepProfile *profile, uint32_t requestedFixedTicks)
{
    auto &domain = CurrentDomain();
    RequireOwnerThread();
    RequireHealthyStep(domain);
    if (profile)
        *profile = {};
    if (!std::isfinite(dt) || dt <= 0)
        throw std::invalid_argument("Fixed physics dt must be positive and finite");
    try {
        const auto epoch = domain.owner.simulation.simulationEpoch, index = domain.owner.simulation.fixedStepIndex;
        if (domain.stepPending) {
            if (domain.stepEpoch != epoch || domain.stepIndex != index)
                throw std::logic_error("Physics step must be consumed with its original epoch and index");
            if (domain.stepCompleted) {
                domain.stepPending = domain.stepCompleted = false;
                domain.fixedGpuPhase = PhysicsDomain::FixedGpuPhase::Idle;
                return true;
            }
        } else {
            domain.completedFixedTicks = 0;
            if (domain.UsesGpu()) {
                if (!ServiceParticipantPreparation())
                    return false;
                auto &rendering = domain.rendering;
                if (rendering.ready || (rendering.pendingAsync && !rendering.pendingAsync->pendingAsyncSeal))
                    SceneManager::Instance().PublishPhysicsStateToRenderer();
                // Retain the observed value before the next writer. Observation copies
                // are host work and do not gate the integration that follows.
                if (!domain.participants.empty())
                    FreezeParticipantOutputs(domain);
            }
            RefreshBodySurfaces(domain);
            domain.stepEpoch = epoch;
            domain.stepIndex = index;
            domain.admittedDeltaTime = dt;
            domain.requestedFixedTicks = requestedFixedTicks;
            domain.admittedGravity = JPH::Vec3(domain.gravity.x, domain.gravity.y, domain.gravity.z);
            const auto &config = EngineConfig::Get();
            if (config.physicsVelocitySteps < 0 || config.physicsPositionSteps < 0 || config.physicsCollisionSteps <= 0)
                throw std::invalid_argument("Physics iterations and substeps are invalid");
            if (!domain.UsesGpu())
                domain.admittedCpuSettings = JoltCpuScene::CaptureSettings(config);
            domain.admittedSubsteps = static_cast<uint32_t>(config.physicsCollisionSteps);
            // Own this fixed identity before waiting for an earlier visual
            // control. Scripts and accounting cannot be replayed meanwhile.
            domain.stepPending = true;
            domain.solverStarted = false;
            domain.fixedGpuPhase = PhysicsDomain::FixedGpuPhase::Solver;
        }
        if (!AdvanceFixedStep(domain, false))
            return false;
        if (profile)
            profile->joltNs = domain.lastStepDeviceNs;
        domain.stepPending = domain.stepCompleted = false;
        domain.fixedGpuPhase = PhysicsDomain::FixedGpuPhase::Idle;
        return true;
    } catch (...) {
        FailStep(domain);
        throw;
    }
}

std::vector<PhysicsWorld::DomainStepFailure>
PhysicsWorld::StepDomainsParallel(const std::vector<PhysicsDomain *> &domains, float dt,
                                  const std::function<void(RuntimeWorld &)> &publish)
{
    RequireOwnerThread();
    if (!std::isfinite(dt) || dt <= 0.0f)
        throw std::invalid_argument("Fixed physics dt must be positive and finite");
    if (domains.empty())
        return {};

    const auto &config = EngineConfig::Get();
    if (config.physicsVelocitySteps < 0 || config.physicsPositionSteps < 0 || config.physicsCollisionSteps <= 0)
        throw std::invalid_argument("Physics iterations and substeps are invalid");
    const auto substeps = static_cast<uint32_t>(config.physicsCollisionSteps);

    std::vector<PhysicsDomain *> cpuDomains;
    std::vector<PhysicsDomain *> gpuDomains;
    cpuDomains.reserve(domains.size());
    gpuDomains.reserve(domains.size());
    const auto live = [](const PhysicsDomain &domain) {
        return !domain.retiring && domain.owner.simulation.isPlaying && !domain.owner.handle->destroyRequested;
    };
    for (auto *domain : domains) {
        if (!live(*domain))
            continue;
        RequireHealthyStep(*domain);
        if (domain->stepPending)
            throw std::logic_error("StepDomainsParallel requires idle PhysicsDomains without an in-flight step");
        (domain->UsesGpu() ? gpuDomains : cpuDomains).push_back(domain);
    }

    std::vector<DomainStepFailure> failures;
    const auto fail = [&](PhysicsDomain &domain, std::exception_ptr error) {
        if (!live(domain))
            return;
        if (domain.fixedGpuPhase != PhysicsDomain::FixedGpuPhase::Failed)
            FailStep(domain);
        failures.push_back({&domain, std::move(error)});
    };
    const auto service = [&](PhysicsDomain &domain, const auto &action) {
        if (!live(domain))
            return;
        const auto epoch = domain.owner.simulation.simulationEpoch;
        try {
            const WorldExecutionScope scope(&domain.owner);
            action();
        } catch (...) {
            if (domain.owner.simulation.simulationEpoch == epoch)
                fail(domain, std::current_exception());
        }
    };
    const auto admit = [this, dt, substeps](PhysicsDomain &domain) {
        RefreshBodySurfaces(domain);
        domain.stepEpoch = domain.owner.simulation.simulationEpoch;
        domain.stepIndex = domain.owner.simulation.fixedStepIndex;
        domain.admittedDeltaTime = dt;
        domain.requestedFixedTicks = 1;
        domain.admittedGravity = JPH::Vec3(domain.gravity.x, domain.gravity.y, domain.gravity.z);
        domain.admittedSubsteps = substeps;
        domain.stepPending = true;
        domain.fixedGpuPhase = PhysicsDomain::FixedGpuPhase::Solver;
    };
    const auto complete = [&](PhysicsDomain &domain) {
        domain.stepPending = domain.stepCompleted = false;
        domain.fixedGpuPhase = PhysicsDomain::FixedGpuPhase::Idle;
        publish(domain.owner);
        if (auto failure = std::exchange(domain.deferredFixedFailure, {}))
            std::rethrow_exception(failure);
    };

    if (!cpuDomains.empty()) {
        const auto cpuSettings = JoltCpuScene::CaptureSettings(config);
        struct CpuSolve
        {
            PhysicsDomain *domain;
            std::exception_ptr failure;
        };
        std::vector<CpuSolve> solves;
        solves.reserve(cpuDomains.size());
        for (auto *domain : cpuDomains) {
            domain->completedFixedTicks = 0;
            service(*domain, [&] {
                if (!m_cpuServices) {
                    std::lock_guard lock(m_domainsMutex);
                    m_cpuServices = std::make_unique<CpuServices>(config);
                }
                admit(*domain);
                domain->admittedCpuSettings = cpuSettings;
                domain->solverStarted = true;
                if (!EnsureStaticBoundaries(*domain))
                    throw std::runtime_error("CPU physics static boundary preparation did not complete");
                PrepareCpuFixed(*domain);
                if (domain->cpuFixedAdmitted)
                    solves.push_back({domain, {}});
            });
        }

        const auto solve = [&](uint32_t index) {
            auto &task = solves[index];
            try {
                const WorldExecutionScope scope(&task.domain->owner);
                SolveCpuFixed(*task.domain);
            } catch (...) {
                task.failure = std::current_exception();
            }
        };
        if (solves.size() > 1 && JobSystem::IsAvailable()) {
            JobSystem::Get().ParallelFor(static_cast<uint32_t>(solves.size()), solve, JobDomain::Physics,
                                         JobPriority::Critical);
        } else {
            for (uint32_t i = 0; i < static_cast<uint32_t>(solves.size()); ++i)
                solve(i);
        }
        for (auto &task : solves)
            if (task.failure)
                fail(*task.domain, std::move(task.failure));

        if (cpuDomains.size() > 1 && JobSystem::IsAvailable()) {
            std::vector<std::exception_ptr> finishFailures(cpuDomains.size());
            std::vector<uint8_t> poseChanged(cpuDomains.size(), 0);
            JobSystem::Get().ParallelFor(
                static_cast<uint32_t>(cpuDomains.size()),
                [&](uint32_t index) {
                    auto *domain = cpuDomains[index];
                    if (!live(*domain) || domain->fixedGpuPhase == PhysicsDomain::FixedGpuPhase::Failed)
                        return;
                    const auto epoch = domain->owner.simulation.simulationEpoch;
                    try {
                        const WorldExecutionScope scope(&domain->owner);
                        FinishFixed(*domain);
                        domain->completedFixedTicks = 1;
                        const auto pub = PublishCpuPoses(*domain, CpuPresentationAlpha(*domain));
                        poseChanged[index] = pub.changed ? 1u : 0u;
                    } catch (...) {
                        if (domain->owner.simulation.simulationEpoch == epoch)
                            finishFailures[index] = std::current_exception();
                    }
                },
                JobDomain::Physics, JobPriority::Critical);
            // PrepareCpuFixed acquired these locks on the owner thread. Release
            // them here, after all workers join and before a callback can stop
            // or query any other world in the batch.
            for (auto *domain : cpuDomains)
                domain->cpuFixedQueryWrite.reset();
            for (size_t i = 0; i < cpuDomains.size(); ++i) {
                auto *domain = cpuDomains[i];
                if (finishFailures[i]) {
                    fail(*domain, std::move(finishFailures[i]));
                    continue;
                }
                if (domain->fixedGpuPhase == PhysicsDomain::FixedGpuPhase::Failed)
                    continue;
                service(*domain, [&] {
                    if (poseChanged[i])
                        SceneManager::Instance().NotifyPhysicsPresentation();
                    complete(*domain);
                });
            }
        } else {
            for (auto *domain : cpuDomains) {
                if (domain->fixedGpuPhase == PhysicsDomain::FixedGpuPhase::Failed)
                    continue;
                service(*domain, [&] {
                    FinishFixed(*domain);
                    domain->cpuFixedQueryWrite.reset();
                    domain->completedFixedTicks = 1;
                    complete(*domain);
                });
            }
        }
    }

    if (!gpuDomains.empty()) {
        for (auto *domain : gpuDomains) {
            domain->completedFixedTicks = 0;
            service(*domain, [&] {
                if (!ServiceParticipantPreparation())
                    throw std::runtime_error("GPU physics participant initialization is still pending");
                auto &rendering = domain->rendering;
                if (rendering.ready || (rendering.pendingAsync && !rendering.pendingAsync->pendingAsyncSeal))
                    SceneManager::Instance().PublishPhysicsStateToRenderer();
                if (!domain->participants.empty())
                    FreezeParticipantOutputs(*domain);
                admit(*domain);
                domain->solverStarted = false;
                if (!TryBeginFixed(*domain, true))
                    throw std::runtime_error("GPU physics fixed-step admission could not start");
                domain->solverStarted = true;
            });
        }

        // Failed device work is retained by the batch and observed by its own worlds.
        (void)DispatchInxPhyGpuFixed(false);
        std::vector<PhysicsDomain *> continuations;
        for (auto *domain : gpuDomains) {
            if (domain->fixedGpuPhase == PhysicsDomain::FixedGpuPhase::Failed)
                continue;
            service(*domain, [&] {
                if (AdvanceFixedStep(*domain, true, true))
                    complete(*domain);
                else
                    continuations.push_back(domain);
            });
        }
        // Accept and publish the original batch before waiting for member-local
        // replacements to copy state and finish their remaining ticks.
        for (auto *domain : continuations) {
            service(*domain, [&] {
                if (!AdvanceFixedStep(*domain, true))
                    throw std::runtime_error("GPU physics fixed-step batch did not complete");
                complete(*domain);
            });
        }
    }
    return failures;
}

bool PhysicsWorld::AdvanceFixedStep(PhysicsDomain &domain, bool synchronous, bool stopAfterAttempt)
{
    RequireHealthyStep(domain);
    try {
        for (;;) {
            if (!domain.solverStarted && !(domain.solverStarted = TryBeginFixed(domain, synchronous)))
                return false;
            if (domain.UsesGpu()) {
                if (!AdvanceGpuJob(domain, synchronous) || !domain.PublishInxPhyGpuFixed())
                    return false;
                if (domain.nativeFixedAdmission) {
                    if (stopAfterAttempt)
                        return false;
                    continue;
                }
                AcceptStaticFixedMoves(domain);
                domain.stepCompleted = true;
            } else {
                FinishFixed(domain);
                domain.cpuFixedQueryWrite.reset();
                domain.completedFixedTicks = 1;
            }
            return true;
        }
    } catch (...) {
        if (domain.UsesGpu() && domain.completedFixedTicks && domain.nativeFixedAdmission) {
            // A later attempt could fail while preparing the larger device
            // allocation. The earlier accepted publication still owns its state.
            domain.deferredFixedFailure = std::current_exception();
            domain.RetireInxPhyGpuFixedAdmission();
            AcceptStaticFixedMoves(domain);
            domain.stepCompleted = true;
            return true;
        }
        FailStep(domain);
        throw;
    }
}

void PhysicsWorld::RetryCapacityBodyCreations(PhysicsDomain &domain)
{
    const WorldExecutionScope ownerScope(&domain.owner);
    auto &world = domain.owner;
    auto &store = PhysicsECSStore::Instance();
    // Revisit only the existing actor factory/residency queues. No scripts,
    // clocks, fixed callbacks or unrelated world work are replayed here.
    for (const auto handle : store.ConsumePendingBodyCreations(world))
        if (store.IsValid(handle) &&
            (store.GetActor(handle).bodyId == UINT32_MAX || NeedsBodyBindingChange(store.GetActor(handle))))
            store.RegisterActor(handle);
    for (const auto id : store.ConsumePendingBroadphaseRemoves(world))
        RemoveBodyFromBroadphase(id);
    AddBodiesBatch(store.ConsumePendingBroadphaseAdds(world));
    store.DrainPendingJoints(world);
}
bool PhysicsWorld::HasPendingStep() const noexcept
{
    auto &domain = CurrentDomain();
    return domain.stepPending;
}
bool PhysicsWorld::HasCpuControl(const PhysicsDomain &domain) const noexcept
{
    return domain.cpuControl &&
           (domain.cpuControl->HasPending() || !domain.cpuScene->UsesIgnoredPairs(domain.colliderPairSnapshot));
}

bool PhysicsWorld::HasRunningGpuFixed(const PhysicsDomain &domain) const noexcept
{
    return domain.nativeFixedAdmission && domain.nativeFixedAdmission->batch &&
           domain.nativeFixedAdmission->batch->InFlight();
}

void PhysicsWorld::EnrollHotTrackedBody(PhysicsDomain &domain, uint32_t bodyId) const
{
    if (!domain.UsesGpu() || !domain.owner.simulation.isPlaying)
        return;
    const auto epoch = domain.owner.simulation.simulationEpoch;
    auto &tracked = domain.hotTrackedBodies;
    if (domain.hotTrackedEpoch != epoch) {
        tracked.clear();
        domain.hotTrackedRows.reset();
        domain.hotTrackedEpoch = epoch;
    }
    const auto pos = std::lower_bound(tracked.begin(), tracked.end(), bodyId);
    if (pos == tracked.end() || *pos != bodyId) {
        if (tracked.size() >= 512)
            return;
        tracked.insert(pos, bodyId);
        domain.hotTrackedRows.reset();
    }
    domain.hotTrackedSteps = 100;
}

void PhysicsWorld::EnrollHotTrackedJoint(PhysicsDomain &domain, uint64_t jointId) const
{
    if (!domain.UsesGpu() || !domain.owner.simulation.isPlaying)
        return;
    const auto epoch = domain.owner.simulation.simulationEpoch;
    if (domain.hotTrackedJointsEpoch != epoch) {
        domain.hotTrackedJoints.clear();
        domain.hotTrackedJointsEpoch = epoch;
    }
    auto &tracked = domain.hotTrackedJoints;
    const auto pos = std::lower_bound(tracked.begin(), tracked.end(), jointId);
    if (pos == tracked.end() || *pos != jointId) {
        if (tracked.size() >= 256)
            return;
        tracked.insert(pos, jointId);
    }
    domain.stickyFixedJointsSteps = 300;
}

bool PhysicsWorld::HasDomainControl(PhysicsDomain &domain) const
{
    return HasDomainControl(domain, false);
}

bool PhysicsWorld::HasDomainControl(PhysicsDomain &domain, bool poseOnly) const
{
    // A rejected GPU proposal has consumed the dirty bit but its replacement
    // still has to be published before queries may reuse the previous layout.
    return domain.nativeBodyLayoutDirty || domain.nativeNeedsLayout ||
           (!domain.gpuBodyCommands.empty() && !(poseOnly && CanDeferFixedForces(domain))) ||
           HasPendingSceneControl(domain);
}

bool PhysicsWorld::HasPendingSceneControl(PhysicsDomain &domain) const
{
    const auto &world = domain.owner;
    const auto &store = *world.stores.physics;
    return domain.pendingRagdollHead || HasCpuControl(domain) || domain.nativeEdit || domain.nativeTopology ||
           domain.gpuJointLayoutDirty || domain.HasGpuJointEdits() || store.HasDirtyColliders(world) ||
           store.HasPendingBodyCreations(world) || store.HasPendingBroadphaseAdds(world) ||
           store.HasPendingBroadphaseRemoves(world) || store.HasPendingJointDependencies(world) ||
           // Surface revisions are global, but RefreshBodySurfaces only visits resident bodies.
           (!domain.bodyIds.empty() && PhysicMaterial::GetSurfaceRevision() != domain.surfaceRevision);
}

void PhysicsWorld::RefreshRenderPoses()
{
    auto &domain = CurrentDomain();
    RequireOwnerThread();
    if (!m_initialized || domain.retiring || domain.fixedGpuPhase == PhysicsDomain::FixedGpuPhase::Failed)
        return;
    auto &manager = SceneManager::Instance();
    if (!domain.stepPending && !manager.HasPendingFixedStep() && !IsFixedPublicationHeld(domain)) {
        try {
            if (domain.UsesGpu()) {
                auto &rendering = domain.rendering;
                if (rendering.ready || (rendering.pendingAsync && !rendering.pendingAsync->pendingAsyncSeal))
                    manager.PublishPhysicsStateToRenderer();
                return;
            }
            if (domain.cpuControl) {
                RefreshBodySurfaces(domain);
                if (HasCpuControl(domain))
                    ApplyCpuControl(domain);
            }
            if (!domain.cpuPoses.empty() || !domain.cpuInterpolated.empty())
                manager.PublishPhysicsStateToRenderer();
        } catch (...) {
            FailStep(domain);
            throw;
        }
    }
}

bool PhysicsWorld::ServiceInitialRenderPoses()
{
    auto &domain = CurrentDomain();
    auto &manager = SceneManager::Instance();
    if (!m_initialized || !domain.UsesGpu() || domain.owner.stores.physics->GetAliveRigidbodyCount(domain.owner) == 0 ||
        manager.GetActiveMeshRenderers().empty())
        return true;
    if (!ServiceInxPhyGpuEdits(domain))
        return false;
    manager.PublishPhysicsStateToRenderer();
    return true;
}

bool PhysicsWorld::PrepareInitialGpuFixed()
{
    auto &domain = CurrentDomain();
    if (!domain.UsesGpu()) {
        if (domain.owner.stores.physics->GetAliveRigidbodyCount(domain.owner) == 0 && domain.pendingStatic.empty())
            return true;
        if (!EnsureStaticBoundaries(domain))
            return false;
        ApplyCpuControl(domain);
        return true;
    }
    if (!PollStartupGpuPrograms(true))
        return false;
    if (domain.owner.stores.physics->GetAliveRigidbodyCount(domain.owner) == 0 && !HasActiveParticipants())
        return true;
    const auto substeps = EngineConfig::Get().physicsCollisionSteps;
    if (substeps <= 0)
        throw std::invalid_argument("Physics substeps must be positive");
    return EnsureStaticBoundaries(domain) && PrepareInxPhyGpuTopology(domain, static_cast<uint32_t>(substeps), false);
}

bool PhysicsWorld::IsFixedPublicationHeld(const PhysicsDomain &domain) const noexcept
{
    const auto &simulation = domain.owner.simulation;
    return domain.stepEpoch == simulation.simulationEpoch && domain.stepIndex == simulation.fixedStepIndex &&
           (domain.contacts.dispatching || (domain.stepPending && domain.stepCompleted) ||
            (simulation.fixedHasPhysics && simulation.fixedPhase == RuntimeWorld::FixedPhase::Publication));
}
bool PhysicsWorld::ServicePausedAuthorPresentation()
{
    auto &domain = CurrentDomain();
    RequireOwnerThread();
    RequireHealthyStep(domain);
    if (IsFixedPublicationHeld(domain) || !m_initialized)
        return true;
    if (domain.retiring)
        return false;
    const auto applyAuthors = [&] {
        TransformECSStore::PhysicsPoseReadScope authored(*domain.owner.stores.transforms);
        SceneManager::Instance().SyncDraggedTransforms(0.0f, false);
        RefreshBodySurfaces(domain);
        ApplyCpuControl(domain);
    };
    try {
        if (domain.stepPending && !domain.stepCompleted && !AdvanceFixedStep(domain, false))
            return false;
        if (!IsFixedPublicationHeld(domain)) {
            applyAuthors();
            if (domain.UsesGpu() && !ServiceInxPhyGpuEdits(domain))
                return false;
            SceneManager::Instance().PublishPhysicsStateToRenderer();
        }
        return true;
    } catch (...) {
        FailStep(domain);
        throw;
    }
}

void PhysicsWorld::CancelPendingStep() noexcept
{
    auto &domain = CurrentDomain();
    domain.RetireInxPhyGpuFixed();
    if (domain.UsesGpu()) {
        auto &rendering = domain.rendering;
        rendering.bindings.Clear();
        rendering.ready.reset();
        rendering.pendingAsync.reset();
        rendering.acceptedKeys.reset();
    }
    GpuPublicationReader::Cancel(domain.participantInitialization);
    CancelPointerHover();
    while (!domain.gpuJointAuthors.empty())
        domain.RetireGpuJoint(domain.gpuJointAuthors.begin()->first);
    domain.cpuContacts.Close();
    SuspendRagdolls(domain);
    domain.contacts.Close();
    RetireCpuJointRoutes(domain);
    domain.cpuFixedQueryWrite.reset();
    domain.cpuControl.reset();
    domain.cpuScene.reset();
    domain.cpuPublication = {};
    domain.cpuFixedAdmitted = false;
    domain.cpuParticipants.clear();
    domain.pendingStaticMoves.clear();
    domain.admittedStaticMoves.clear();
    if (auto pose = std::exchange(domain.presentationPoseReads, {}))
        GpuPublicationReader::Cancel(pose->request);
    domain.cpuPoses.clear();
    domain.cpuInterpolated.clear();
    auto &world = domain.owner;
    auto &store = *world.stores.physics;
    store.ForEachAliveActor([&](PhysicsActorData &actor) {
        if (actor.runtimeWorld != &world || actor.bodyId == UINT32_MAX)
            return;
        // A backend may already be closed. The public directory still owns
        // these identities until this boundary.
        const auto *registration = FindBodyRegistration(actor.bodyId);
        if (!registration || &store.GetActor(registration->actor) != &actor)
            return;
        store.CancelBroadphaseAdd(world, actor.bodyId);
        store.CancelBroadphaseRemove(world, actor.bodyId);
        if (!actor.sceneSuspended)
            domain.recreateActors.push_back(registration->actor);
        UnregisterBodyIdentity(domain, actor.bodyId);
        actor.bodyId = UINT32_MAX;
        actor.bodyInBroadphase = false;
        actor.jointEndpointBodyId = UINT32_MAX;
    });
    store.ForEachAliveRigidbody([&](RigidbodyECSData &body) {
        if (store.IsValid(body.actorHandle) && store.GetActor(body.actorHandle).runtimeWorld == &world)
            body.physicsTargetSources = {};
    });
    domain.bodyActors.clear();
    domain.stepPending = domain.stepCompleted = false;
    domain.fixedGpuPhase = PhysicsDomain::FixedGpuPhase::Idle;
    domain.requestedMotion.clear();
}
void PhysicsWorld::FlushAuthoring(PhysicsDomain &domain) const
{
    const WorldExecutionScope ownerScope(&domain.owner);
    if (domain.flushingAuthoring)
        return;
    FlagScope flushing(domain.flushingAuthoring);
    TransformECSStore::PhysicsPoseReadScope authored(*domain.owner.stores.transforms);
    SceneManager::Instance().EnsurePhysicsQueriesCurrent();
    const_cast<PhysicsWorld *>(this)->RefreshBodySurfaces(domain);
}
void PhysicsWorld::RunCpuControl(PhysicsDomain &domain) const
{
    RequireOwnerThread();
    const WorldExecutionScope ownerScope(&domain.owner);
    RequireHealthyStep(domain);
    if (domain.synchronousRead)
        throw std::logic_error("Physics query cannot reenter its synchronous source");
    FlagScope reading(domain.synchronousRead);
    if (!IsFixedPublicationHeld(domain))
        const_cast<PhysicsWorld *>(this)->CompleteDomainStep(domain);
    if (IsFixedPublicationHeld(domain))
        return;
    FlushAuthoring(domain);
    ApplyCpuControl(domain);
}

void PhysicsWorld::ApplyCpuControl(PhysicsDomain &domain) const
{
    if (domain.cpuControl) {
        const std::unique_lock queryWrite(domain.cpuScene->QueryMutex());
        const bool pairsChanged = domain.cpuScene->SetIgnoredPairs(CaptureColliderPairs(domain));
        const bool commandsChanged = domain.cpuControl->ApplyControl(
            [this](uint32_t, const auto &ids) { const_cast<PhysicsWorld *>(this)->RetireCpuJointRoutes(ids); });
        if (pairsChanged || commandsChanged) {
            domain.cpuControl->PublishApplied();
            CaptureCpuPoses(domain, false);
            if (domain.cpuPublication.worldId != domain.owner.id ||
                domain.cpuPublication.simulationEpoch != domain.owner.simulation.simulationEpoch)
                domain.cpuPublication = {domain.owner.id, domain.owner.simulation.simulationEpoch, 0};
            domain.queryGeneration.fetch_add(1, std::memory_order_release);
            domain.requestedMotion.clear();
        }
    }
}

void PhysicsWorld::SealSpatialQuery(PhysicsDomain &domain) const
{
    RequireOwnerThread();
    RequireHealthyStep(domain);
    const WorldExecutionScope ownerScope(&domain.owner);
    if (domain.synchronousRead)
        throw std::logic_error("Physics query cannot reenter its synchronous source");
    FlagScope reading(domain.synchronousRead);
    if (!IsFixedPublicationHeld(domain))
        const_cast<PhysicsWorld *>(this)->CompleteDomainStep(domain);
    if (IsFixedPublicationHeld(domain))
        return;

    FlushAuthoring(domain);
    const_cast<PhysicsWorld *>(this)->EnsureStaticBoundaries(domain);
    if (HasCpuControl(domain))
        ApplyCpuControl(domain);
}

const physics::inxphygpu::InxPhyGpuFixedPublication &
PhysicsWorld::ReadInxPhyGpuQueryPublication(PhysicsDomain &domain) const
{
    PrepareInxPhyGpuQueries({&domain});
    return InxPhyGpuQueryPublication(domain);
}

} // namespace infernux

namespace infernux
{
bool PhysicsWorld::HasPendingControl() const noexcept
{
    return HasDomainControl(CurrentDomain());
}
void PhysicsWorld::CompletePendingStep()
{
    CompleteDomainStep(CurrentDomain());
}
} // namespace infernux

namespace infernux
{
void PhysicsWorld::RunPreparedWork(PhysicsDomain &domain, PhysicsGpuWork prepared) const
{
    const WorldExecutionScope ownerScope(&domain.owner);
    const_cast<PhysicsWorld *>(this)->EnsureGpuPublicationReader().Run(std::move(prepared));
}
} // namespace infernux

namespace infernux
{
PhysicsDomain &PhysicsWorld::CurrentDomain() const
{
    return *SceneManager::Instance().CurrentWorld().physics;
}
PhysicsDomain &PhysicsWorld::DomainForActor(const PhysicsActorData &actor) const
{
    if (!actor.runtimeWorld)
        throw std::logic_error("Physics actor has no published RuntimeWorld owner");
    return *actor.runtimeWorld->physics;
}
void PhysicsWorld::RegisterBodyIdentity(PhysicsDomain &domain, uint32_t bodyId, PhysicsActorHandle actor,
                                        Backend backend)
{
    // Stop retains the handles for recreation and cannot allocate. Reserve
    // for all registered bodies, including any earlier withdrawals still queued.
    const size_t required = domain.recreateActors.size() + domain.bodyIds.size() + 1;
    if (required > domain.recreateActors.capacity())
        domain.recreateActors.reserve(std::max(required, 2 * domain.recreateActors.capacity()));
    const auto [insertedIt, insertedOk] = domain.bodyActors.emplace(bodyId, BodyRegistration{actor, backend});
    if (!insertedOk)
        throw std::logic_error("Duplicate physics body identity");
    try {
        if (bodyId < kFastBodyDirectoryLimit) {
            const uint32_t chunkIdx = bodyId >> kBodyChunkBits;
            const uint32_t slotIdx = bodyId & (kBodyChunkSize - 1u);
            BodyDirectoryChunk *chunk = m_bodyChunks[chunkIdx].load(std::memory_order_acquire);
            if (!chunk) {
                auto *candidate = new BodyDirectoryChunk();
                if (m_bodyChunks[chunkIdx].compare_exchange_strong(chunk, candidate, std::memory_order_acq_rel,
                                                                   std::memory_order_acquire)) {
                    chunk = candidate;
                } else {
                    delete candidate;
                }
            }
            chunk->slots[slotIdx].domain.store(&domain, std::memory_order_relaxed);
            chunk->slots[slotIdx].registration.store(&insertedIt->second, std::memory_order_release);
        } else {
            std::unique_lock overflowLock(m_overflowBodyMutex);
            m_overflowBodies[bodyId] = {&domain, &insertedIt->second};
        }
        domain.bodyIds.insert(bodyId);
        if (backend == Backend::StaticBoundary) {
            domain.pendingStatic.insert(bodyId);
        }
    } catch (...) {
        if (bodyId < kFastBodyDirectoryLimit) {
            if (auto *chunk = m_bodyChunks[bodyId >> kBodyChunkBits].load(std::memory_order_acquire)) {
                auto &slot = chunk->slots[bodyId & (kBodyChunkSize - 1u)];
                slot.registration.store(nullptr, std::memory_order_release);
                slot.domain.store(nullptr, std::memory_order_release);
            }
        } else {
            std::unique_lock overflowLock(m_overflowBodyMutex);
            m_overflowBodies.erase(bodyId);
        }
        domain.bodyActors.erase(bodyId);
        domain.bodyIds.erase(bodyId);
        domain.pendingStatic.erase(bodyId);
        throw;
    }
    domain.MarkInxPhyGpuTopology();
    ++domain.bodyIdentityRevision;
}
void PhysicsWorld::UnregisterBodyIdentity(PhysicsDomain &domain, uint32_t bodyId) noexcept
{
    if (bodyId < kFastBodyDirectoryLimit) {
        if (auto *chunk = m_bodyChunks[bodyId >> kBodyChunkBits].load(std::memory_order_acquire)) {
            auto &slot = chunk->slots[bodyId & (kBodyChunkSize - 1u)];
            slot.registration.store(nullptr, std::memory_order_release);
            slot.domain.store(nullptr, std::memory_order_release);
        }
    } else {
        std::unique_lock overflowLock(m_overflowBodyMutex);
        m_overflowBodies.erase(bodyId);
    }
    domain.bodyActors.erase(bodyId);
    domain.bodyIds.erase(bodyId);
    ++domain.bodyIdentityRevision;
    auto &tracked = domain.hotTrackedBodies;
    const auto hot = std::lower_bound(tracked.begin(), tracked.end(), bodyId);
    if (hot != tracked.end() && *hot == bodyId) {
        tracked.erase(hot);
        domain.hotTrackedRows.reset();
    }
    domain.pendingStatic.erase(bodyId);
    domain.pendingStaticMoves.erase(bodyId);
    if (domain.UsesGpu()) {
        auto &commands = domain.gpuBodyCommands;
        commands.erase(std::remove_if(commands.begin(), commands.end(),
                                      [bodyId](const auto &entry) { return entry.command.bodyId == bodyId; }),
                       commands.end());
        domain.MarkInxPhyGpuTopology();
    }
}
std::pair<PhysicsDomain *, const PhysicsWorld::BodyRegistration *>
PhysicsWorld::FindBodyEntry(uint32_t bodyId) const noexcept
{
    PhysicsDomain *domain = nullptr;
    const BodyRegistration *reg = nullptr;
    if (bodyId < kFastBodyDirectoryLimit) {
        if (const auto *chunk = m_bodyChunks[bodyId >> kBodyChunkBits].load(std::memory_order_acquire)) {
            const auto &slot = chunk->slots[bodyId & (kBodyChunkSize - 1u)];
            reg = slot.registration.load(std::memory_order_acquire);
            if (reg)
                domain = slot.domain.load(std::memory_order_relaxed);
        }
    } else {
        std::shared_lock overflowLock(m_overflowBodyMutex);
        const auto entry = m_overflowBodies.find(bodyId);
        if (entry != m_overflowBodies.end()) {
            domain = entry->second.first;
            reg = entry->second.second;
        }
    }
    if (!domain || !reg)
        return {nullptr, nullptr};
    const auto &store = *domain->owner.stores.physics;
    const auto handle = reg->actor;
    if (!store.IsValid(handle) || store.GetActor(handle).bodyId != bodyId)
        return {nullptr, nullptr};
    return {domain, reg};
}
const PhysicsWorld::BodyRegistration *PhysicsWorld::FindBodyRegistration(uint32_t bodyId) const noexcept
{
    return FindBodyEntry(bodyId).second;
}
PhysicsWorld::Backend PhysicsWorld::ReadBodyBackend(PhysicsDomain &domain, uint32_t bodyId) const
{
    const auto *registration = FindBodyRegistration(bodyId);
    if (!registration)
        throw std::invalid_argument("Physics body identity is invalid or retired");

    if (domain.UsesGpu())
        return Backend::Gpu;
    if (domain.stepPending && !domain.stepCompleted)
        const_cast<PhysicsWorld *>(this)->CompleteDomainStep(domain);
    if (IsFixedPublicationHeld(domain)) {
        if (!domain.cpuScene || !domain.cpuScene->HasBody(bodyId))
            throw std::logic_error("Physics body has no accepted representation in this Fixed publication");
    } else if (registration->backend == Backend::StaticBoundary) {
        const_cast<PhysicsWorld *>(this)->EnsureStaticBoundary(domain, bodyId);
    }
    return Backend::Cpu;
}

PhysicsActorHandle PhysicsWorld::FindBodyActor(uint32_t bodyId) const noexcept
{
    const auto *registration = FindBodyRegistration(bodyId);
    return registration ? registration->actor : PhysicsActorHandle{};
}
PhysicsActorData &PhysicsWorld::ActorForBody(uint32_t bodyId) const
{
    const auto [domain, registration] = FindBodyEntry(bodyId);
    if (!domain || !registration)
        throw std::invalid_argument("Physics body identity is invalid or retired");
    return domain->owner.stores.physics->GetActor(registration->actor);
}
PhysicsDomain &PhysicsWorld::DomainForBody(uint32_t bodyId) const
{
    return DomainForActor(ActorForBody(bodyId));
}
PhysicsDomain &PhysicsWorld::DomainForComponent(const Component &component) const
{
    auto *object = component.GetGameObject();
    if (auto *world = (object && object->GetScene()) ? object->GetScene()->GetRuntimeWorld() : nullptr) {
        const auto &store = *world->stores.physics;
        const auto actor = store.FindActor(object);
        if (store.IsValid(actor))
            return DomainForActor(store.GetActor(actor));
        return *world->physics;
    }
    const auto &store = PhysicsECSStore::Instance();
    const auto actor = store.FindActor(object);
    if (store.IsValid(actor))
        return DomainForActor(store.GetActor(actor));
    throw std::logic_error("Physics component has no published RuntimeWorld owner");
}
uint64_t PhysicsWorld::GetQueryGeneration() const noexcept
{
    return CurrentDomain().queryGeneration.load(std::memory_order_acquire);
}
bool PhysicsWorld::IsContactEventStreamEnabled() const noexcept
{
    return CurrentDomain().contactEventStreamEnabled;
}
bool PhysicsWorld::IsContactImpulseStreamEnabled() const noexcept
{
    return CurrentDomain().contactImpulseStreamEnabled;
}
void PhysicsWorld::BeginRetireDomain(RuntimeWorld &world) noexcept
{
    const WorldExecutionScope ownerScope(&world);
    auto &domain = *world.physics;
    // Components still run OnDisable/OnDestroy after the numerical owner closes.
    // Retire their accepted body/target identities through the same cancellation
    // boundary as Stop, while the shared directory can still resolve them.
    CancelPendingStep();
    domain.recreateActors.clear();
    domain.retiring = true;
    for (const auto &entry : domain.participants)
        if (const auto participant = entry.lock())
            participant->Retire();
    domain.participants.clear();
    RetireRagdolls(domain);
    // Accepted continuations may still own pending jobs; WorldManager retains world.
}
bool PhysicsWorld::CanRetireDomain(const RuntimeWorld &world) const noexcept
{
    const auto &native = world.physics->nativeRuntime;
    const auto &topology = world.physics->nativeTopology;
    const auto candidate = world.physics->retiringFixedCandidate.lock();
    return (!native || native->CanRetire()) && (!candidate || candidate->CanRetire()) &&
           (!topology || !topology->batch->runtime || topology->batch->runtime->CanRetire());
}
void PhysicsWorld::RetireDomain(PhysicsDomain &domain) noexcept
{
    RetireRagdolls(domain);
    std::lock_guard lock(m_domainsMutex);
    m_domains.erase(&domain);
}
} // namespace infernux
