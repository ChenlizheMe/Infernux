// SPDX-FileCopyrightText: 2026 Infernux contributors
// SPDX-License-Identifier: Apache-2.0
//
// PhysicsWorld lifecycle, domain registration, fixed-step scheduling, CPU/GPU render pose
// publication, and O(1) body identity directory.

#include "PhysicsWorldInternal.h"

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


}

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
    if (m_ownerThreadId != std::thread::id{} && m_ownerThreadId != std::this_thread::get_id())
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
    m_domains.insert(&domain);
    auto &store = PhysicsECSStore::Instance();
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
    if (!m_cpuServices)
        m_cpuServices = std::make_unique<CpuServices>(EngineConfig::Get());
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
    for (auto *domain : m_domains) {
        domain->RetireInxPhyGpuFixed();
        domain->nativeTopology.reset();
        domain->nativeRuntime.reset();
        while (!domain->gpuJointAuthors.empty())
            domain->RetireGpuJoint(domain->gpuJointAuthors.begin()->first);
        domain->rendering.bindings.Clear();
        domain->rendering.ready.reset();
        if (auto pose = std::exchange(domain->presentationPoseReads, {}))
            GpuPublicationReader::Cancel(pose->request);
        GpuPublicationReader::Cancel(domain->participantOutput);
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
    m_bodyActors.clear();
    m_bodyDirectory.clear();
    for (auto *domain : m_domains) {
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
    m_domains.clear();
    m_runningGpuBatches.clear();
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
    const auto &store = PhysicsECSStore::Instance();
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
    for (const auto id : bodies)
        policy.CaptureActor(domain.owner, store.GetActor(FindBodyRegistration(id)->actor));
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
    QueueStaticFixedMoves(domain);
    auto policy = CaptureContactPolicy(domain);
    domain.admittedContactPolicy = std::move(policy);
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
        const ContactStreamIdentity identity{domain.owner.id, domain.stepEpoch, domain.stepIndex};
        const auto error = domain.cpuContacts.Step(m_cpuServices->execution, *domain.cpuScene, domain.admittedDeltaTime,
                                                   domain.admittedSubsteps, identity, domain.admittedContactPolicy, {});
        if (error != JPH::EPhysicsUpdateError::None)
            throw std::runtime_error("CPU physics exceeded its configured native capacity");
    }
    return true;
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
        domain.cpuPublication = identity;
        CaptureCpuPoses(domain, true);
    }
    domain.queryGeneration.fetch_add(1, std::memory_order_release);
    domain.requestedMotion.clear();
    domain.stepCompleted = true;
    domain.cpuFixedQueryWrite.reset();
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
    const auto &store = PhysicsECSStore::Instance();
    if (!store.IsValid(actorHandle))
        return nullptr;
    const auto &actor = store.GetActor(actorHandle);
    const auto *owner = actor.owner;
    auto *body = actor.rigidbody;
    if (actor.bodyId != id || actor.runtimeWorld != &domain.owner || actor.sceneSuspended || !owner || owner->IsDestroying() ||
        !owner->IsActiveInHierarchy() || !body || !body->IsEnabled() || body->IsBeingDestroyed() ||
        body->IsDestroyed() || body->GetECSHandle() != rigidbodyHandle)
        return nullptr;
    return body;
}

void PhysicsWorld::RebaseCpuPoseDescendants(const GameObject &parent) const
{
    const auto &domain = CurrentDomain();
    if (!domain.cpuScene)
        return;
    auto &store = PhysicsECSStore::Instance();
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

    auto &store = PhysicsECSStore::Instance();
    TransformECSStore::PhysicsPoseReadScope publishing(TransformECSStore::Instance());
    using PoseTarget = PhysicsDomain::CpuPoseTarget;
    // Depth buckets persist across publications so a large root-only scene
    // reuses their capacity instead of reallocating every Fixed.
    auto &byDepth = domain.cpuPoseLevels;
    for (auto &level : byDepth)
        level.clear();
    if (byDepth.empty())
        byDepth.resize(1);
    const auto collect = [&](PoseTarget target) {
        size_t depth = 0;
        for (auto *parent = target.body->GetGameObject()->GetParent(); parent; parent = parent->GetParent())
            ++depth;
        if (byDepth.size() <= depth)
            byDepth.resize(depth + 1);
        byDepth[depth].push_back(target);
    };
    const auto pending = [&](uint32_t id) -> const PhysicsDomain::CpuPose * {
        const auto index = m_bodyActors.at(id).cpuPoseIndex;
        return index < domain.cpuPoses.size() && domain.cpuPoses[index].pose.bodyId == id ? &domain.cpuPoses[index]
                                                                                          : nullptr;
    };
    for (const auto &sample : domain.cpuPoses)
        if (auto *body = ResolveCpuPoseBody(domain, sample.pose.bodyId, sample.actor, sample.rigidbody))
            collect({body, sample.pose.bodyId, &sample});
    if (advanceInterpolation) {
        for (auto it = domain.cpuInterpolated.begin(); it != domain.cpuInterpolated.end();) {
            if (auto *body = FindCpuPoseBody(domain, *it)) {
                if (!pending(*it))
                    collect({body, *it});
                ++it;
            } else {
                it = domain.cpuInterpolated.erase(it);
            }
        }
    }
    PhysicsPosePublication publication;
    std::unordered_set<GameObject *> visited;
    if (byDepth.size() > 1)
        visited.reserve(domain.cpuPoses.size() + domain.cpuInterpolated.size());
    const auto apply = [&](auto &&self, GameObject *object, PoseTarget target, bool ancestorMoved) -> void {
        // Roots occur once in the pose list. Descendants can also be reached
        // through a moved ancestor before their own depth is published.
        if (object->GetParent() && !visited.insert(object).second)
            return;
        if (ancestorMoved) {
            const auto handle = store.FindActor(object);
            if (store.IsValid(handle)) {
                const auto id = store.GetActor(handle).bodyId;
                if (auto *body = FindCpuPoseBody(domain, id))
                    target = {body, id, pending(id)};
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
                else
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
        const auto &job = rendering.ready;
        if (!job)
            return {};
        FrameWorkOwner::Scope publication(*m_gpuWork);
        const bool authorUnchanged = job->keys == CaptureRenderKeys() &&
                                     job->bodyIdentityRevision == domain.bodyIdentityRevision &&
                                     RenderAuthorsCommitted(domain);
        const bool gpuPublished = rendering.bindings.Publish(*job->output, job->numericalGeneration, authorUnchanged);
        rendering.acceptedKeys.reset();
        // Record the state after our own publication changes the render revision.
        // An older export can still publish valid rows without certifying the current author set.
        if (gpuPublished) {
            manager.NotifyPhysicsPresentation();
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
    domain.RetireInxPhyGpuFixed();
    GpuPublicationReader::Cancel(domain.participantInitialization);
    domain.cpuContacts.CancelPending();
    domain.fixedGpuPhase = PhysicsDomain::FixedGpuPhase::Failed;
    domain.stepCompleted = false;
}
void PhysicsWorld::RefreshBodySurfaces(PhysicsDomain &domain)
{
    const auto revision = PhysicMaterial::GetSurfaceRevision();
    if (revision == domain.surfaceRevision)
        return;
    auto &store = PhysicsECSStore::Instance();
    TransformECSStore::PhysicsPoseReadScope authored(TransformECSStore::Instance());
    for (const auto id : domain.bodyIds) {
        auto &actor = store.GetActor(m_bodyActors.at(id).actor);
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
    return true;
}

bool PhysicsWorld::ServiceParticipantOutputs()
{
    RequireOwnerThread();
    auto &domain = CurrentDomain();
    if (domain.retiring || domain.owner.handle->destroyRequested)
        return true; // The existing retirement chain synchronously cancels leases.
    RequireHealthyStep(domain);
    std::vector<std::shared_ptr<PhysicsParticipant>> observers;
    for (const auto &entry : domain.participants)
        if (const auto owner = entry.lock(); owner && owner->HasPendingOutputs())
            observers.push_back(owner);
    if (observers.empty() && !domain.participantOutput)
        return true;
    if (domain.participantOutput) {
        if (!GpuPublicationReader::Ready(*domain.participantOutput))
            return false;
        domain.participantOutput.reset();
    }
    // Observe a previously admitted solver without advancing it from an output reader.
    if (domain.stepPending && !domain.stepCompleted)
        return false;
    if (std::any_of(observers.begin(), observers.end(), [](const auto &owner) { return !owner->IsReady(); })) {
        (void)ServiceParticipantPreparation();
        return false;
    }
    if (observers.empty())
        return true;
    const auto &clock = domain.owner.simulation;
    auto epoch = clock.simulationEpoch, step = clock.publishedFixedStepIndex;
    bool fixed = false;
    if (domain.nativeFixedPublication) {
        const auto &publication = domain.nativeFixedPublication->WorldState(domain.owner.id);
        step = publication.identity.fixedStepIndex;
        fixed = domain.nativeFixedPublication->IsFixed();
    }
    PhysicsGpuWork copies;
    for (auto it = observers.rbegin(); it != observers.rend(); ++it) {
        if (!(*it)->PublishResidentOutputs(epoch, step, fixed))
            continue;
        auto tail = std::move(copies);
        copies = {nullptr, [owner = *it, epoch, step, fixed, tail = std::move(tail)]() mutable {
                      return ContinuePhysicsGpuWork(owner->PrepareOutputs(epoch, step, fixed),
                                                    [tail = std::move(tail)]() mutable { return std::move(tail); });
                  }};
    }
    if (!copies.continueWork)
        return true;
    domain.participantOutput = EnsureGpuPublicationReader().Enqueue(std::move(copies));
    return false;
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
            // A registered observation owns the earliest safe state before any
            // later numerical writer, including the next fixed integration.
            if ((domain.UsesGpu() && !ServiceParticipantPreparation()) || !ServiceParticipantOutputs())
                return false;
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
        domain.stepPending = domain.stepCompleted = false;
        domain.fixedGpuPhase = PhysicsDomain::FixedGpuPhase::Idle;
        return true;
    } catch (...) {
        FailStep(domain);
        throw;
    }
}
bool PhysicsWorld::AdvanceFixedStep(PhysicsDomain &domain, bool synchronous)
{
    RequireHealthyStep(domain);
    try {
        if (!domain.solverStarted && !(domain.solverStarted = TryBeginFixed(domain, synchronous)))
            return false;
        if (domain.UsesGpu()) {
            if (!AdvanceGpuJob(domain, synchronous) || !domain.PublishInxPhyGpuFixed())
                return false;
            AcceptStaticFixedMoves(domain);
            domain.stepCompleted = true;
        } else {
            FinishFixed(domain);
            domain.completedFixedTicks = 1;
        }
        return true;
    } catch (...) {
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

bool PhysicsWorld::HasDomainControl(PhysicsDomain &domain) const
{
    return HasDomainControl(domain, false);
}

bool PhysicsWorld::HasDomainControl(PhysicsDomain &domain, bool poseOnly) const
{
    const auto &world = domain.owner;
    const auto &store = PhysicsECSStore::Instance();
    return domain.pendingRagdollHead || HasCpuControl(domain) || domain.nativeEdit || domain.nativeTopology ||
           domain.nativeBodyLayoutDirty || domain.gpuJointLayoutDirty ||
           (!domain.gpuBodyCommands.empty() && !(poseOnly && CanDeferFixedForces(domain))) ||
           !domain.gpuJointEdits.empty() || store.HasDirtyColliders(world) || store.HasPendingBodyCreations(world) ||
           store.HasPendingBroadphaseAdds(world) || store.HasPendingBroadphaseRemoves(world) ||
           store.HasPendingJointDependencies(world) || (PhysicMaterial::GetSurfaceRevision() != domain.surfaceRevision);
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
    if (!m_initialized || !domain.UsesGpu() ||
        PhysicsECSStore::Instance().GetAliveRigidbodyCount(domain.owner) == 0 ||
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
    if (!domain.UsesGpu() || (PhysicsECSStore::Instance().GetAliveRigidbodyCount(domain.owner) == 0 &&
                             !HasActiveParticipants()))
        return true;
    const auto substeps = EngineConfig::Get().physicsCollisionSteps;
    if (substeps <= 0)
        throw std::invalid_argument("Physics substeps must be positive");
    return EnsureStaticBoundaries(domain) && PrepareInxPhyGpuTopology(domain, static_cast<uint32_t>(substeps), false) &&
           domain.nativeRuntime->PrepareFixedPipelines();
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
        TransformECSStore::PhysicsPoseReadScope authored(TransformECSStore::Instance());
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
        rendering.acceptedKeys.reset();
    }
    GpuPublicationReader::Cancel(domain.participantInitialization);
    GpuPublicationReader::Cancel(domain.participantOutput);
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
    domain.pendingStaticMoves.clear();
    domain.admittedStaticMoves.clear();
    if (auto pose = std::exchange(domain.presentationPoseReads, {}))
        GpuPublicationReader::Cancel(pose->request);
    domain.cpuPoses.clear();
    domain.cpuInterpolated.clear();
    auto &world = domain.owner;
    auto &store = PhysicsECSStore::Instance();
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
    TransformECSStore::PhysicsPoseReadScope authored(TransformECSStore::Instance());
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
    const auto [insertedIt, insertedOk] = m_bodyActors.emplace(bodyId, BodyRegistration{actor, backend});
    if (!insertedOk)
        throw std::logic_error("Duplicate physics body identity");
    try {
        if (bodyId < kFastBodyDirectoryLimit) {
            if (bodyId >= m_bodyDirectory.size())
                m_bodyDirectory.resize(std::max<size_t>(static_cast<size_t>(bodyId) + 1, m_bodyDirectory.size() * 2), nullptr);
            m_bodyDirectory[bodyId] = &insertedIt->second;
        }
        domain.bodyIds.insert(bodyId);
        if (backend == Backend::StaticBoundary) {
            domain.pendingStatic.insert(bodyId);
        }
    } catch (...) {
        if (bodyId < m_bodyDirectory.size())
            m_bodyDirectory[bodyId] = nullptr;
        m_bodyActors.erase(bodyId);
        domain.bodyIds.erase(bodyId);
        domain.pendingStatic.erase(bodyId);
        throw;
    }
    domain.MarkInxPhyGpuTopology();
    ++domain.bodyIdentityRevision;
}
void PhysicsWorld::UnregisterBodyIdentity(PhysicsDomain &domain, uint32_t bodyId) noexcept
{
    if (bodyId < m_bodyDirectory.size())
        m_bodyDirectory[bodyId] = nullptr;
    m_bodyActors.erase(bodyId);
    domain.bodyIds.erase(bodyId);
    ++domain.bodyIdentityRevision;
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
const PhysicsWorld::BodyRegistration *PhysicsWorld::FindBodyRegistration(uint32_t bodyId) const noexcept
{
    const BodyRegistration *reg = nullptr;
    if (bodyId < m_bodyDirectory.size()) {
        reg = m_bodyDirectory[bodyId];
    } else if (bodyId >= kFastBodyDirectoryLimit) {
        const auto entry = m_bodyActors.find(bodyId);
        if (entry != m_bodyActors.end())
            reg = &entry->second;
    }
    if (!reg)
        return nullptr;
    const auto &store = PhysicsECSStore::Instance();
    const auto handle = reg->actor;
    if (!store.IsValid(handle) || store.GetActor(handle).bodyId != bodyId)
        return nullptr;
    return reg;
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
    auto &store = PhysicsECSStore::Instance();
    const auto handle = FindBodyActor(bodyId);
    if (!store.IsValid(handle))
        throw std::invalid_argument("Physics body identity is invalid or retired");
    return store.GetActor(handle);
}
PhysicsDomain &PhysicsWorld::DomainForBody(uint32_t bodyId) const
{
    return DomainForActor(ActorForBody(bodyId));
}
PhysicsDomain &PhysicsWorld::DomainForComponent(const Component &component) const
{
    auto *object = component.GetGameObject();
    const auto &store = PhysicsECSStore::Instance();
    const auto actor = store.FindActor(object);
    if (store.IsValid(actor))
        return DomainForActor(store.GetActor(actor));
    if (!object || !object->GetScene() || !object->GetScene()->GetRuntimeWorld())
        throw std::logic_error("Physics component has no published RuntimeWorld owner");
    return *object->GetScene()->GetRuntimeWorld()->physics;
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
    return (!native || native->CanRetire()) &&
           (!topology || !topology->batch->runtime || topology->batch->runtime->CanRetire());
}
void PhysicsWorld::RetireDomain(PhysicsDomain &domain) noexcept
{
    RetireRagdolls(domain);
    m_domains.erase(&domain);
}
} // namespace infernux
