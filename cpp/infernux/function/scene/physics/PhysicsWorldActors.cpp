// SPDX-FileCopyrightText: 2026 Infernux contributors
// SPDX-License-Identifier: Apache-2.0
//
// Rigidbody and Collider registration, shape rebinding, force/impulse/velocity commands,
// kinematic and static boundary motion, sleep control, and collider pair filtering.

#include <Jolt/Jolt.h>
#include <Jolt/Physics/Collision/Shape/EmptyShape.h>
#include "../ArticulationBody.h"
#include "../Joint.h"
#include "PhysicsShapeLeaves.h"
#include "PhysicsWorldInternal.h"

namespace infernux
{
struct PhysicsWorld::CachedGpuActorCapture
{
    const PhysicsActorAuthoring *author = nullptr;
    uint64_t shapeRevision = UINT64_MAX;
    float gravityFactor = 1.0f;
    physics::inxphygpu::InxPhyGpuSceneCapture capture;
};

namespace
{
const JPH::RefConst<JPH::Shape> &SharedEmptyShape()
{
    (void)PhysicsWorld::Instance();
    static const JPH::RefConst<JPH::Shape> s_empty(new JPH::EmptyShape());
    return s_empty;
}

bool HasActiveEnabledCollider(const PhysicsActorData &actor)
{
    for (const auto *col : actor.colliders)
        if (col && !col->IsBeingDestroyed() && col->IsEnabled() && col->GetGameObject()->IsActiveInHierarchy())
            return true;
    return false;
}

void ValidateArticulationCartesianCommand(const PhysicsActorData &actor, bool poseOnly)
{
    const auto *body = dynamic_cast<const ArticulationBody *>(actor.rigidbody);
    if (!body)
        return;
    if (body->FindParentArticulationBody())
        throw std::invalid_argument(
            "Rigidbody motion commands do not support ArticulationBody links; use generalized-coordinate APIs");
    if (!poseOnly && body->IsImmovable() && !body->IsKinematic())
        throw std::invalid_argument("Rigidbody motion commands require a movable ArticulationBody root");
}
} // namespace

PhysicsWorld::Backend PhysicsWorld::SelectBodyBackend(const PhysicsActorData &actor,
                                                      const BodyRegistration *existing) const
{
    if (!actor.rigidbody)
        return Backend::StaticBoundary;
    if (existing && existing->rigidbody == actor.rigidbody->GetECSHandle() &&
        (!actor.rigidbody->IsEnabled() || actor.runtimeWorld->simulation.isPlaying))
        return existing->backend;
    if (!actor.rigidbody->IsEnabled())
        return Backend::StaticBoundary;
    return DomainForActor(actor).UsesGpu() ? Backend::Gpu : Backend::Cpu;
}
bool PhysicsWorld::NeedsBodyBindingChange(const PhysicsActorData &actor) const
{
    const auto *existing = FindBodyRegistration(actor.bodyId);
    if (!existing)
        return false;
    const auto backend = SelectBodyBackend(actor, existing);
    return existing->backend != backend ||
           (backend != Backend::StaticBoundary && existing->rigidbody != actor.rigidbody->GetECSHandle());
}

bool PhysicsWorld::EnsureStaticBoundary(PhysicsDomain &domain, uint32_t id)
{
    auto &entry = domain.bodyActors.at(id);
    if (entry.backend != Backend::StaticBoundary)
        throw std::logic_error("Only a collider-only actor can supply a static boundary");
    if (entry.stagedOn) {
        domain.pendingStatic.erase(id);
        return true;
    }
    if (domain.UsesGpu()) {
        entry.stagedOn = Backend::Gpu;
        domain.pendingStatic.erase(id);
        domain.MarkInxPhyGpuTopology();
        return true;
    }
    auto &boundary = *entry.staticModel;
    EnsureCpuReady(domain);
    auto &prepared = *boundary.pending;
    boundary.ApplyPose(prepared);
    domain.cpuControl->StageActor(id, entry.actor, prepared);
    if (entry.staticResident)
        domain.cpuControl->AddBodies({id});
    entry.stagedOn = Backend::Cpu;
    boundary.pending.reset();
    domain.pendingStatic.erase(id);
    return true;
}

bool PhysicsWorld::EnsureStaticBoundaries(PhysicsDomain &domain)
{
    if (domain.pendingStatic.empty())
        return true;
    if (domain.UsesGpu()) {
        while (!domain.pendingStatic.empty())
            if (!EnsureStaticBoundary(domain, *domain.pendingStatic.begin()))
                return false;
        return true;
    }

    EnsureCpuReady(domain);
    std::vector<uint32_t> pendingIds(domain.pendingStatic.begin(), domain.pendingStatic.end());
    std::vector<uint32_t> residentIds;
    residentIds.reserve(pendingIds.size());
    for (const uint32_t id : pendingIds) {
        auto &entry = domain.bodyActors.at(id);
        if (entry.backend != Backend::StaticBoundary)
            throw std::logic_error("Only a collider-only actor can supply a static boundary");
        if (entry.stagedOn) {
            domain.pendingStatic.erase(id);
            continue;
        }
        auto &boundary = *entry.staticModel;
        auto &prepared = *boundary.pending;
        boundary.ApplyPose(prepared);
        domain.cpuControl->StageActor(id, entry.actor, prepared);
        if (entry.staticResident)
            residentIds.push_back(id);
        entry.stagedOn = Backend::Cpu;
        boundary.pending.reset();
        domain.pendingStatic.erase(id);
    }
    if (!residentIds.empty())
        domain.cpuControl->AddBodies(std::move(residentIds));
    return true;
}
uint32_t PhysicsWorld::StageNewBody(const PhysicsActorData &actor, PhysicsActorHandle handle, Backend backend,
                                    bool resident)
{
    auto &domain = DomainForActor(actor);
    auto &store = *domain.owner.stores.physics;
    const bool boundary = backend == Backend::StaticBoundary;
    auto authoring = PhysicsActorAuthoring::Capture(actor);
    if (!authoring)
        return UINT32_MAX;
    std::optional<PreparedCpuActor> cpu;
    if (domain.UsesGpu() || boundary)
        RegisterDomain(domain);
    else
        EnsureCpuReady(domain);
    if (!domain.UsesGpu()) {
        cpu =
            PrepareJoltCpuActor(std::move(*authoring), SceneManager::Instance().IsPhysicsAuthoringWorld(domain.owner));
        cpu->reservedCreation = actor.reservedCpuCreation;
    }

    const auto id = store.AllocateBodyIdentity();
    RegisterBodyIdentity(domain, id, handle, backend);
    auto &entry = domain.bodyActors.at(id);
    try {
        if (boundary) {
            entry.staticResident = resident;
            entry.staticModel = std::make_shared<PhysicsStaticBoundaryModel>(*actor.owner->GetTransform());
            if (cpu) {
                cpu->publication.sharedGeometryRevision = entry.stagedShapeRevision;
                entry.staticModel->Hold(std::move(*cpu));
            }
        } else {
            entry.rigidbody = actor.rigidbody->GetECSHandle();
            if (cpu) {
                domain.cpuControl->StageActor(id, handle, std::move(*cpu));
                entry.stagedOn = Backend::Cpu;
            }
        }
        if (domain.UsesGpu()) {
            entry.nativeAuthor = std::make_shared<PhysicsActorAuthoring>(std::move(*authoring));
            entry.stagedOn = Backend::Gpu;
            domain.pendingStatic.erase(id);
            // A script cannot select a new rigidbody until it has an ID.
            // Cover its first sample only in worlds already observing motion.
            if (!boundary && domain.stepIndex && domain.freshMotionBodies.size() < 512 &&
                (!domain.nextFixedMotion.empty() || domain.hotTrackedSteps || domain.stickyFixedMotionSteps))
                domain.freshMotionBodies.push_back(id);
        }
    } catch (...) {
        UnregisterBodyIdentity(domain, id);
        throw;
    }
    store.GetActor(handle).reservedCpuCreation.reset();
    return id;
}
uint32_t PhysicsWorld::CreateBody(PhysicsActorData &actor)
{
    RequireOwnerThread();
    auto &store = actor.runtimeWorld ? *actor.runtimeWorld->stores.physics : PhysicsECSStore::Instance();
    const auto handle = store.FindActor(actor.owner);
    if (!store.IsValid(handle) || actor.bodyId != UINT32_MAX)
        throw std::logic_error("Physics body creation requires an ECS actor without a body");
    const auto id = StageNewBody(actor, handle, SelectBodyBackend(actor, nullptr), true);
    if (id != UINT32_MAX)
        actor.bodyId = id;
    return id;
}
void PhysicsWorld::RetireStagedBody(PhysicsDomain &domain, uint32_t id, const BodyRegistration &registration)
{
    if (registration.HasCpuBody() && domain.cpuControl)
        domain.cpuControl->RetireActor(id);
    if (registration.HasGpuBody())
        domain.rendering.bindings.RetireBody(id);
}
void PhysicsWorld::DestroyBody(uint32_t id)
{
    RequireOwnerThread();
    const auto [domainPtr, registration] = FindBodyEntry(id);
    if (!domainPtr || !registration)
        return;
    auto &domain = *domainPtr;
    RetireStagedBody(domain, id, *registration);
    UnregisterBodyIdentity(domain, id);
    domain.requestedMotion.erase(id);
}
bool PhysicsWorld::RebindBody(PhysicsActorData &actor)
{
    auto &domain = DomainForActor(actor);
    auto &store = *domain.owner.stores.physics;
    const auto id = actor.bodyId;
    auto &entry = domain.bodyActors.at(id);
    // A sealed Fixed owns the old binding until publication finishes. A
    // capacity retry before solver admission may still stage the new binding.
    if ((domain.stepPending && domain.solverStarted) ||
        (IsFixedPublicationHeld(domain) && !domain.retainingSceneTopology)) {
        store.QueueBodyCreation(entry.actor);
        return false;
    }
    const auto backend = SelectBodyBackend(actor, &entry);
    const bool boundary = backend == Backend::StaticBoundary;
    const bool stage = domain.UsesGpu() || !boundary || entry.stagedOn.has_value();
    const bool resident = actor.owner->IsActiveInHierarchy() && !actor.sceneSuspended &&
                          ((actor.rigidbody && actor.rigidbody->IsEnabled()) || actor.primaryCollider);
    const auto rigidbody = boundary ? PhysicsECSStore::RigidbodyHandle{} : actor.rigidbody->GetECSHandle();

    TransformECSStore::PhysicsPoseReadScope authored(*domain.owner.stores.transforms);
    const auto revision = entry.stagedShapeRevision + 1;
    auto authoring = PhysicsActorAuthoring::Capture(actor, entry.nativeAuthor.get());
    if (!authoring)
        return false;
    std::optional<PreparedCpuActor> cpu;
    std::shared_ptr<PhysicsActorAuthoring> native;
    if (domain.UsesGpu()) {
        native = std::make_shared<PhysicsActorAuthoring>(std::move(*authoring));
    } else {
        cpu =
            PrepareJoltCpuActor(std::move(*authoring), SceneManager::Instance().IsPhysicsAuthoringWorld(domain.owner));
        cpu->publication.sharedGeometryRevision = revision;
        if (stage)
            EnsureCpuReady(domain);
    }
    auto staticModel = boundary ? std::make_shared<PhysicsStaticBoundaryModel>(*actor.owner->GetTransform()) : nullptr;
    const bool resetMotion = entry.rigidbody != rigidbody || entry.backend != backend;
    // Joint endpoint ownership belongs to the old component generation even
    // though the body's public ID remains the same.
    DestroyConstraintsForBody(id);
    if (native) {
        entry.nativeAuthor = std::move(native);
        entry.stagedOn = Backend::Gpu;
    } else if (!stage) {
        staticModel->Hold(std::move(*cpu));
    } else {
        const auto position = cpu->settings.mPosition;
        const auto rotation = cpu->settings.mRotation;
        domain.cpuControl->StageActor(id, entry.actor, std::move(*cpu), resetMotion);
        if (entry.stagedOn && resetMotion)
            domain.cpuControl->Queue(id, JoltCpuControl::Pose{position, rotation});
        if (!resident && entry.stagedOn)
            domain.cpuControl->Queue(id, JoltCpuControl::Remove{});
        entry.stagedOn = Backend::Cpu;
    }

    domain.pendingStatic.erase(id);
    if (boundary && !entry.stagedOn)
        domain.pendingStatic.insert(id);
    const auto poseIndex = entry.cpuPoseIndex;
    if (poseIndex < domain.cpuPoses.size() && domain.cpuPoses[poseIndex].pose.bodyId == id)
        domain.cpuPoses[poseIndex].pose.bodyId = UINT32_MAX;
    entry.cpuPoseIndex = SIZE_MAX;
    domain.cpuInterpolated.erase(id);
    domain.requestedMotion.erase(id);
    store.CancelBroadphaseAdd(domain.owner, id);
    store.CancelBroadphaseRemove(domain.owner, id);
    entry.backend = backend;
    entry.rigidbody = rigidbody;
    entry.staticModel = std::move(staticModel);
    entry.staticResident = resident;
    entry.stagedShapeRevision = revision;
    domain.MarkInxPhyGpuTopology();
    domain.pendingStaticMoves.erase(id);
    actor.bodyInBroadphase = resident;
    if (resident)
        store.QueueBroadphaseAdd(domain.owner, id);
    return true;
}
bool PhysicsWorld::CanQueueRigidbodyCommand(uint32_t id, const Rigidbody &body) const
{
    RequireOwnerThread();
    const auto *registration = FindBodyRegistration(id);
    if (!registration || registration->rigidbody != body.GetECSHandle())
        return false;
    const auto &domain = DomainForBody(id);
    if (domain.UsesGpu())
        return registration->backend == Backend::Gpu;
    if (registration->backend == Backend::Cpu)
        return domain.cpuControl && domain.cpuControl->HasStagedRigidbody(id, body.GetECSHandle());
    return false;
}
void PhysicsWorld::UpdateBodyShape(Collider *collider, const Collider *exclude)
{
    if (!collider)
        throw std::invalid_argument("Physics shape update requires a Collider");
    const auto *obj = collider->GetGameObject();
    auto *world = (obj && obj->GetScene()) ? obj->GetScene()->GetRuntimeWorld() : nullptr;
    auto &store = world ? *world->stores.physics : PhysicsECSStore::Instance();
    const auto handle = store.GetCollider(collider->GetECSHandle()).actorHandle;
    if (store.IsValid(handle))
        UpdateBodyShape(store.GetActor(handle), exclude);
}
void PhysicsWorld::StageActorModel(PhysicsActorData &actor, const PhysicsActorData &author,
                                   const std::function<void(PhysicsActorAuthoring &)> &edit)
{
    RequireOwnerThread();
    auto &domain = DomainForActor(actor);
    if (NeedsBodyBindingChange(actor)) {
        domain.owner.stores.physics->QueueBodyCreation(domain.bodyActors.at(actor.bodyId).actor);
        return;
    }
    RequireHealthyStep(domain);
    auto &entry = domain.bodyActors.at(actor.bodyId);
    const auto revision = entry.stagedShapeRevision + 1;
    auto authoring = PhysicsActorAuthoring::Capture(author, entry.nativeAuthor.get());
    if (!authoring)
        return;
    if (edit)
        edit(*authoring);
    if (domain.UsesGpu()) {
        entry.nativeAuthor = std::make_shared<PhysicsActorAuthoring>(std::move(*authoring));
    } else {
        auto prepared =
            PrepareJoltCpuActor(std::move(*authoring), SceneManager::Instance().IsPhysicsAuthoringWorld(domain.owner));
        prepared.publication.sharedGeometryRevision = revision;
        if (entry.staticModel)
            entry.staticModel->ApplyPose(prepared);
        if (entry.HasCpuBody())
            domain.cpuControl->StageActor(actor.bodyId, entry.actor, std::move(prepared));
        else
            entry.staticModel->Hold(std::move(prepared));
    }
    entry.stagedShapeRevision = revision;
    domain.MarkInxPhyGpuTopology();
    if (!entry.staticModel && actor.rigidbody)
        actor.rigidbody->FlushPendingBodyCommands();
}
void PhysicsWorld::UpdateBodyShape(PhysicsActorData &actor, const Collider *exclude)
{
    if (!exclude) {
        StageActorModel(actor, actor);
        return;
    }
    auto author = actor;
    author.colliders.erase(std::remove(author.colliders.begin(), author.colliders.end(), exclude),
                           author.colliders.end());
    StageActorModel(actor, author);
}
void PhysicsWorld::SetBodyPosition(uint32_t id, const glm::vec3 &position, const glm::quat &rotation,
                                   bool cancelKinematicMove)
{
    QueueBodyPose(id, &position, &rotation, cancelKinematicMove);
}
void PhysicsWorld::SetBodyPositionOnly(uint32_t id, const glm::vec3 &position)
{
    QueueBodyPose(id, &position, nullptr, true);
}
void PhysicsWorld::SetBodyRotationOnly(uint32_t id, const glm::quat &rotation)
{
    QueueBodyPose(id, nullptr, &rotation, true);
}
void PhysicsWorld::QueueBodyPose(uint32_t id, const glm::vec3 *position, const glm::quat *rotation, bool cancelMove)
{
    RequireOwnerThread();
    auto &domain = DomainForBody(id);
    const auto &entry = domain.bodyActors.at(id);
    const auto p = position ? Vector(*position) : glm::vec4{};
    const auto q = rotation ? Rotation(*rotation) : glm::vec4{};
    RecordStaticPose(domain, id, position, rotation, cancelMove);
    if (entry.HasCpuBody())
        domain.cpuControl->Queue(id, JoltCpuControl::Pose{position ? std::make_optional(CpuPosition(p)) : std::nullopt,
                                                          rotation ? std::make_optional(CpuRotation(q)) : std::nullopt,
                                                          cancelMove});
    if (entry.HasGpuBody()) {
        const auto normRot = rotation ? std::make_optional(glm::quat(q.w, q.x, q.y, q.z)) : std::nullopt;
        QueueGpuBodyCommand(domain,
                            {id, PhysicsBodyCommand::Pose{position ? std::make_optional(*position) : std::nullopt,
                                                          normRot, cancelMove}});
        domain.MarkGpuPoseDiscontinuity(id);
    }
}
void PhysicsWorld::SetBodyPositionsBatch(const std::vector<PhysicsBodyPoseUpdate> &updates)
{
    RequireOwnerThread();
    for (const auto &u : updates) {
        auto &domain = DomainForBody(u.bodyId);
        if (domain.bodyActors.at(u.bodyId).HasGpuBody()) {
            RequireGpuCommandOwner(domain);
            ValidateArticulationCartesianCommand(ActorForBody(u.bodyId), true);
        }
        (void)Vector(u.position);
        (void)Rotation(u.rotation);
    }
    for (const auto &u : updates)
        SetBodyPosition(u.bodyId, u.position, u.rotation);
}
void PhysicsWorld::AddBodiesBatch(const std::vector<uint32_t> &bodies)
{
    RequireOwnerThread();
    std::map<PhysicsDomain *, std::vector<uint32_t>> cpuBodies;
    for (const auto id : bodies) {
        auto &domain = DomainForBody(id);
        const auto &entry = domain.bodyActors.at(id);
        if (entry.HasCpuBody())
            cpuBodies[&domain].push_back(id);
    }
    for (auto &[domain, ids] : cpuBodies)
        domain->cpuControl->AddBodies(std::move(ids));
    for (const auto id : bodies) {
        auto &domain = DomainForBody(id);
        auto &entry = domain.bodyActors.at(id);
        domain.MarkInxPhyGpuTopology();
        if (entry.backend == Backend::StaticBoundary)
            entry.staticResident = true;
    }
    for (const auto id : bodies)
        if (auto *body = FindRigidbodyByBodyId(id))
            body->FlushPendingBodyCommands();
}
void PhysicsWorld::RemoveBodyFromBroadphase(uint32_t id, bool preserveVelocity)
{
    RequireOwnerThread();
    const auto *entry = FindBodyRegistration(id);
    if (!entry)
        return;
    auto &domain = DomainForBody(id);
    domain.MarkInxPhyGpuTopology();
    if (entry->HasCpuBody() && domain.cpuControl)
        domain.cpuControl->Queue(id, JoltCpuControl::Remove{preserveVelocity});
    if (entry->backend == Backend::StaticBoundary) {
        domain.bodyActors.at(id).staticResident = false;
        domain.pendingStaticMoves.erase(id);
    }
}
bool PhysicsWorld::IsBodyInBroadphase(uint32_t id) const
{
    RequireOwnerThread();
    if (id == UINT32_MAX)
        return false;
    auto &domain = DomainForBody(id);
    const auto &entry = domain.bodyActors.at(id);
    if (domain.UsesGpu()) {
        const auto &publication = ReadInxPhyGpuQueryPublication(domain);
        return publication.FindPoseBody(publication.WorldRow(domain.owner.id), entry.actor, id).has_value();
    }
    if (entry.HasCpuBody()) {
        RunCpuControl(domain);
        return domain.cpuScene->IsBodyInBroadphase(id);
    }
    return false;
}
void PhysicsWorld::SetBodyMotionType(uint32_t id, int type)
{
    if (type < 0 || type > 2)
        throw std::invalid_argument("Physics motion type must be static, kinematic or dynamic");
    RefreshBodyLayers(id);
}
void PhysicsWorld::RefreshBodyLayers(uint32_t id)
{
    auto &actor = ActorForBody(id);
    StageActorModel(actor, actor);
}
template <typename EditFn> bool PhysicsWorld::TryStageGpuRigidbodyParameters(uint32_t id, EditFn &&edit)
{
    RequireOwnerThread();
    const auto [domainPtr, regPtr] = FindBodyEntry(id);
    if (!domainPtr || !regPtr || !domainPtr->UsesGpu() || !regPtr->HasGpuBody())
        return false;
    auto &domain = *domainPtr;
    auto &entry = *const_cast<BodyRegistration *>(regPtr);
    if (!entry.nativeAuthor || !entry.nativeAuthor->shape || !entry.nativeAuthor->body)
        return false;
    auto &store = *domain.owner.stores.physics;
    auto &actor = store.GetActor(entry.actor);
    if (NeedsBodyBindingChange(actor) || actor.shapeTransformDirty || actor.centerTransformDirty || !actor.rigidbody ||
        !actor.rigidbody->IsEnabled() || actor.rigidbody->IsArticulationBody() ||
        actor.rigidbody->GetAuthoredMassProperties().has_value())
        return false;
    const auto *transform = actor.owner->GetTransform();
    TransformECSStore::PhysicsPoseReadScope authored(transform->Store());
    const auto scale = transform->GetWorldScale();
    if (scale != entry.nativeAuthor->scale || actor.owner->GetLayer() != entry.nativeAuthor->objectLayer)
        return false;
    RequireHealthyStep(domain);
    auto &author = entry.nativeAuthor;
    if (author.use_count() > 1)
        author = std::make_shared<PhysicsActorAuthoring>(*author);
    author->position = transform->GetPosition();
    author->rotation = transform->GetWorldRotation();
    const auto &rbData = store.GetRigidbody(actor.rigidbody->GetECSHandle());
    author->publication.linearVelocity =
        rbData.hasLinearVelocity ? std::make_optional(rbData.linearVelocity) : std::nullopt;
    author->publication.angularVelocity =
        rbData.hasAngularVelocity ? std::make_optional(rbData.angularVelocity) : std::nullopt;
    edit(*author);
    entry.cachedGpuCapture.reset();
    ++entry.stagedShapeRevision;
    domain.MarkInxPhyGpuTopology();
    actor.rigidbody->FlushPendingBodyCommands();
    return true;
}
void PhysicsWorld::SetBodyCollisionDetectionMode(uint32_t id, int mode)
{
    if (TryStageGpuRigidbodyParameters(id, [=](PhysicsActorAuthoring &a) { a.body->collisionDetectionMode = mode; }))
        return;
    RefreshBodyLayers(id);
}
void PhysicsWorld::SetBodyDamping(uint32_t id, float linear, float angular)
{
    if (!std::isfinite(linear) || !std::isfinite(angular) || linear < 0 || angular < 0)
        throw std::invalid_argument("Damping must be finite and nonnegative");
    if (TryStageGpuRigidbodyParameters(id, [=](PhysicsActorAuthoring &a) {
            a.body->drag = linear;
            a.body->angularDrag = angular;
        }))
        return;
    auto &actor = ActorForBody(id);
    StageActorModel(actor, actor, [=](PhysicsActorAuthoring &a) {
        if (a.body) {
            a.body->drag = linear;
            a.body->angularDrag = angular;
        }
    });
}
void PhysicsWorld::SetBodyGravityFactor(uint32_t id, float factor)
{
    if (!std::isfinite(factor))
        throw std::invalid_argument("Gravity factor must be finite");
    RequireOwnerThread();
    const auto [domainPtr, regPtr] = FindBodyEntry(id);
    if (domainPtr && regPtr) {
        auto &domain = *domainPtr;
        auto &entry = *const_cast<BodyRegistration *>(regPtr);
        {
            const auto &actor = domain.owner.stores.physics->GetActor(entry.actor);
            const auto desiredBackend = SelectBodyBackend(actor, &entry);
            const bool bindingChanged =
                entry.backend != desiredBackend ||
                (desiredBackend != Backend::StaticBoundary && entry.rigidbody != actor.rigidbody->GetECSHandle());
            if (!bindingChanged && !(actor.rigidbody && actor.rigidbody->IsArticulationBody())) {
                if (!domain.UsesGpu() && entry.HasCpuBody() && !entry.staticModel) {
                    RequireHealthyStep(domain);
                    domain.cpuControl->Queue(id, JoltCpuControl::GravityFactor{factor});
                    return;
                }
                if (domain.UsesGpu() && entry.HasGpuBody()) {
                    RequireHealthyStep(domain);
                    RequireGpuCommandOwner(domain);
                    auto &author = entry.nativeAuthor;
                    if (author && author->body && author->body->gravityFactor != factor) {
                        // A pending scene transaction may still own the previous body settings.
                        if (author.use_count() > 1)
                            author = std::make_shared<PhysicsActorAuthoring>(*author);
                        author->body->gravityFactor = factor;
                        entry.cachedGpuCapture.reset();
                    }
                    if (domain.nativeRuntime && !domain.nativeNeedsLayout && !domain.nativeTopology) {
                        if (domain.gpuBodyCommands.empty())
                            domain.gpuBodyCommands.reserve(domain.bodyActors.size());
                        domain.gpuBodyCommands.push_back(
                            {domain.owner.id, {id, PhysicsBodyCommand::GravityFactor{factor}}, {}});
                        domain.RequestInxPhyGpuAuthorPresentation();
                    } else {
                        domain.MarkInxPhyGpuTopology();
                    }
                    return;
                }
            }
        }
    }
    auto &actor = ActorForBody(id);
    StageActorModel(actor, actor, [=](PhysicsActorAuthoring &a) {
        if (a.body)
            a.body->gravityFactor = factor;
    });
}
void PhysicsWorld::SetBodyFriction(uint32_t id, float value)
{
    auto &actor = ActorForBody(id);
    StageActorModel(actor, actor, [=](PhysicsActorAuthoring &a) {
        for (auto &surface : a.surfaces)
            surface.friction = value;
    });
}
void PhysicsWorld::SetBodyRestitution(uint32_t id, float value)
{
    auto &actor = ActorForBody(id);
    StageActorModel(actor, actor, [=](PhysicsActorAuthoring &a) {
        for (auto &surface : a.surfaces)
            surface.restitution = value;
    });
}
void PhysicsWorld::SetBodyMaxAngularVelocity(uint32_t id, float value)
{
    if (TryStageGpuRigidbodyParameters(id, [=](PhysicsActorAuthoring &a) { a.body->maxAngularVelocity = value; }))
        return;
    auto &actor = ActorForBody(id);
    StageActorModel(actor, actor, [=](PhysicsActorAuthoring &a) {
        if (a.body)
            a.body->maxAngularVelocity = value;
    });
}
void PhysicsWorld::SetBodyMaxLinearVelocity(uint32_t id, float value)
{
    if (TryStageGpuRigidbodyParameters(id, [=](PhysicsActorAuthoring &a) { a.body->maxLinearVelocity = value; }))
        return;
    auto &actor = ActorForBody(id);
    StageActorModel(actor, actor, [=](PhysicsActorAuthoring &a) {
        if (a.body)
            a.body->maxLinearVelocity = value;
    });
}
void PhysicsWorld::SetBodyAllowedDOFs(uint32_t id, int allowed, float mass)
{
    if (allowed < 0 || (allowed & ~0x3f) != 0)
        throw std::invalid_argument("Allowed degrees of freedom contain unknown bits");
    if (!std::isfinite(mass) || mass <= 0)
        throw std::invalid_argument("Body mass must be positive and finite");
    if (TryStageGpuRigidbodyParameters(id, [=](PhysicsActorAuthoring &a) {
            a.body->constraints = (~allowed & 0x3f) << 1;
            if (!a.body->kinematic || !a.shape->MustBeStatic())
                a.body->mass = PrepareBodyMass(a.shape.GetPtr(), mass, nullptr, a.scale);
            else
                a.body->mass.reset();
        }))
        return;
    auto &actor = ActorForBody(id);
    StageActorModel(actor, actor, [=](PhysicsActorAuthoring &a) {
        if (a.body)
            a.body->constraints = (~allowed & 0x3f) << 1;
    });
}
void PhysicsWorld::ValidateBodyMassProperties(const Rigidbody &body, float mass,
                                              const RigidbodyMassProperties *properties) const
{
    RequireOwnerThread();
    auto *owner = body.GetGameObject();
    auto *world = (owner && owner->GetScene()) ? owner->GetScene()->GetRuntimeWorld() : nullptr;
    auto &tfStore = world ? *world->stores.transforms : TransformECSStore::Instance();
    TransformECSStore::PhysicsPoseReadScope authored(tfStore);
    const auto scale = owner ? owner->GetTransform()->GetWorldScale() : glm::vec3(1);
    if (properties) {
        (void)PrepareBodyMass(nullptr, mass, properties, scale);
        return;
    }
    const auto &store = world ? *world->stores.physics : PhysicsECSStore::Instance();
    const auto handle = store.FindActor(owner);
    if (!store.IsValid(handle))
        return;
    const auto &actor = store.GetActor(handle);
    if (!HasActiveEnabledCollider(actor)) {
        const auto &empty = SharedEmptyShape();
        if (!(body.IsKinematic() && empty->MustBeStatic()))
            (void)PrepareBodyMass(empty.GetPtr(), mass, nullptr, scale);
        return;
    }
    if (actor.bodyId != UINT32_MAX && !actor.shapeTransformDirty && !actor.centerTransformDirty &&
        !body.GetAuthoredMassProperties().has_value()) {
        const auto [domainPtr, regPtr] = FindBodyEntry(actor.bodyId);
        if (domainPtr && regPtr && regPtr->nativeAuthor && regPtr->nativeAuthor->shape &&
            regPtr->nativeAuthor->scale == scale) {
            const auto &cachedShape = regPtr->nativeAuthor->shape;
            if (!(body.IsKinematic() && cachedShape->MustBeStatic()))
                (void)PrepareBodyMass(cachedShape.GetPtr(), mass, nullptr, scale);
            return;
        }
    }
    auto shape = BuildActorShape(actor);
    if (shape && !(body.IsKinematic() && shape->MustBeStatic()))
        (void)PrepareBodyMass(shape.GetPtr(), mass, nullptr, scale);
}
void PhysicsWorld::SetBodyLinearVelocity(uint32_t id, const glm::vec3 &v)
{
    QueueBodyVelocity(id, v, false);
}
void PhysicsWorld::SetBodyAngularVelocity(uint32_t id, const glm::vec3 &v)
{
    QueueBodyVelocity(id, v, true);
}
void PhysicsWorld::QueueBodyVelocity(uint32_t id, const glm::vec3 &v, bool angular)
{
    RequireOwnerThread();
    auto &domain = DomainForBody(id);
    const auto backend = domain.bodyActors.at(id).backend;
    if (backend == Backend::StaticBoundary)
        throw std::invalid_argument("Physics motion command requires a Rigidbody");
    const auto value = Vector(v);
    if (backend == Backend::Cpu) {
        const auto velocity = std::make_optional(CpuVector(value));
        domain.cpuControl->Queue(
            id, JoltCpuControl::Velocity{angular ? std::nullopt : velocity, angular ? velocity : std::nullopt});
        return;
    }
    const auto velocity = std::make_optional(v);
    QueueGpuBodyCommand(domain, {id, PhysicsBodyCommand::Velocity{angular ? std::nullopt : velocity,
                                                                  angular ? velocity : std::nullopt}});
}
void PhysicsWorld::QueueBodyForce(uint32_t id, int kind, int mode, const glm::vec3 &value, const glm::vec3 &point)
{
    RequireOwnerThread();
    auto &domain = DomainForBody(id);
    const auto backend = domain.bodyActors.at(id).backend;
    if (backend == Backend::StaticBoundary)
        throw std::invalid_argument("Physics motion command requires a Rigidbody");
    if (kind < 0 || kind > 2 || mode < 0 || mode > 3)
        throw std::invalid_argument("Invalid physics force kind or mode");
    const auto force = Vector(value);
    const auto origin = kind == 2 ? Vector(point) : glm::vec4{};
    if (backend == Backend::Cpu) {
        domain.cpuControl->Queue(id, JoltCpuControl::Force{static_cast<JoltCpuScene::ForceKind>(kind),
                                                           static_cast<ForceMode>(mode), CpuVector(force),
                                                           CpuPosition(origin)});
        return;
    }
    QueueGpuBodyCommand(domain, {id, PhysicsBodyCommand::Force{static_cast<PhysicsForceKind>(kind),
                                                               static_cast<ForceMode>(mode), value, Vector(origin)}});
}
void PhysicsWorld::AddBodyForce(uint32_t id, const glm::vec3 &v)
{
    QueueBodyForce(id, 0, 0, v);
}
void PhysicsWorld::AddBodyImpulse(uint32_t id, const glm::vec3 &v)
{
    QueueBodyForce(id, 0, 2, v);
}
void PhysicsWorld::AddBodyTorque(uint32_t id, const glm::vec3 &v)
{
    QueueBodyForce(id, 1, 0, v);
}
void PhysicsWorld::AddBodyAngularImpulse(uint32_t id, const glm::vec3 &v)
{
    QueueBodyForce(id, 1, 2, v);
}
void PhysicsWorld::AddBodyForceAtPosition(uint32_t id, const glm::vec3 &v, const glm::vec3 &p)
{
    QueueBodyForce(id, 2, 0, v, p);
}
void PhysicsWorld::AddBodyImpulseAtPosition(uint32_t id, const glm::vec3 &v, const glm::vec3 &p)
{
    QueueBodyForce(id, 2, 2, v, p);
}
void PhysicsWorld::RequireResetPhase() const
{
    auto &domain = CurrentDomain();
    RequireOwnerThread();
    RequireHealthyStep(domain);
    if (domain.stepPending || IsFixedPublicationHeld(domain))
        throw std::logic_error("Physics reset requires a boundary outside contact delivery");
}
void PhysicsWorld::ResetBodyMotionStates(const std::vector<PhysicsBodyMotionState> &states)
{
    RequireOwnerThread();
    for (const auto &s : states) {
        auto &domain = DomainForBody(s.bodyId);
        const auto backend = domain.bodyActors.at(s.bodyId).backend;
        if (backend == Backend::StaticBoundary)
            throw std::invalid_argument("Physics reset requires a Rigidbody");
        if (backend == Backend::Gpu) {
            RequireGpuCommandOwner(domain);
            ValidateArticulationCartesianCommand(ActorForBody(s.bodyId), false);
        }
        if (domain.stepPending || IsFixedPublicationHeld(domain))
            throw std::logic_error("Physics reset requires completed fixed steps");
        (void)Vector(s.position);
        (void)Rotation(s.rotation);
        (void)Vector(s.linearVelocity);
        (void)Vector(s.angularVelocity);
    }
    for (const auto &s : states) {
        auto &domain = DomainForBody(s.bodyId);
        if (domain.bodyActors.at(s.bodyId).backend == Backend::Cpu) {
            auto &control = *domain.cpuControl;
            control.QueueMotionReset({s.bodyId, CpuPosition(Vector(s.position)), CpuRotation(Rotation(s.rotation)),
                                      CpuVector(Vector(s.linearVelocity)), CpuVector(Vector(s.angularVelocity))});
            continue;
        }
        const auto q = Rotation(s.rotation);
        const glm::quat normRot(q.w, q.x, q.y, q.z);
        QueueGpuBodyCommand(domain, {s.bodyId, PhysicsBodyCommand::ResetMotion{s.position, normRot, s.linearVelocity,
                                                                               s.angularVelocity}});
        domain.MarkGpuPoseDiscontinuity(s.bodyId);
    }
}

void PhysicsWorld::EnsureSceneBodiesRegistered(Scene *scene)
{
    auto &domain = *scene->GetRuntimeWorld()->physics;
    RequireOwnerThread();
    FlushAuthoring(domain);
}

std::unique_ptr<physics::inxphygpu::InxPhyGpuSceneSetup>
PhysicsWorld::CaptureInxPhyGpuSceneSetup(PhysicsDomain &domain, bool consumeRestoredReactions) const
{
    using namespace physics::inxphygpu;
    RequireOwnerThread();
    RequireHealthyStep(domain);
    if (consumeRestoredReactions)
        domain.ConsumeRestoredJointReactions();
    auto &world = domain.owner;
    const auto *previous = domain.nativeFixedPublication.get();
    if (domain.nativeSetup && !previous)
        throw std::logic_error("inxphygpu accepted topology is missing its world publication");
    // A world may publish FixedUpdate ticks before its first GPU body is created.
    // Only an accepted device publication can supply a physical predecessor.
    const auto lastPhysicalStep = previous ? previous->WorldState(world.id).identity.fixedStepIndex : 0;
    const ContactStreamIdentity identity{world.id, world.simulation.simulationEpoch, lastPhysicalStep};
    if (domain.stepPending && (domain.solverStarted || domain.fixedGpuPhase != PhysicsDomain::FixedGpuPhase::Solver))
        throw std::logic_error("inxphygpu topology requires the pre-solver boundary");

    const auto &store = *world.stores.physics;
    if (store.HasDirtyColliders(world) || store.HasPendingBodyCreations(world) ||
        store.HasPendingBroadphaseAdds(world) || store.HasPendingBroadphaseRemoves(world) ||
        store.HasPendingJointDependencies(world))
        return nullptr;

    // Registration and ECS storage stay stable during this owner-thread capture.
    // Keep the resolved entries local to this call, including across the sort.
    struct ActorRow
    {
        uint64_t ownerId;
        uint32_t bodyId;
        BodyRegistration *binding;
        const PhysicsActorData *actor;
    };
    std::vector<ActorRow> actorsByOwner;
    actorsByOwner.reserve(domain.bodyActors.size());
    for (auto &[id, binding] : domain.bodyActors) {
        const auto &actor = store.GetActor(binding.actor);
        if (actor.bodyInBroadphase && !actor.sceneSuspended)
            actorsByOwner.push_back({actor.owner->GetID(), id, &binding, &actor});
    }
    // A mesh can finish cooking after other bodies are registered in its world.
    // Model rows follow scene identity independently of that completion order.
    std::sort(actorsByOwner.begin(), actorsByOwner.end(), [](const ActorRow &a, const ActorRow &b) {
        return a.ownerId != b.ownerId ? a.ownerId < b.ownerId : a.bodyId < b.bodyId;
    });

    TransformECSStore::PhysicsPoseReadScope authored(*world.stores.transforms);
    std::vector<InxPhyGpuSceneActor> actors;
    std::vector<InxPhyGpuRegisteredBody> bodies;
    actors.reserve(actorsByOwner.size());
    bodies.reserve(actorsByOwner.size());
    for (const auto &row : actorsByOwner) {
        const auto id = row.bodyId;
        auto &binding = *row.binding;
        const auto &actor = *row.actor;
        auto captured = binding.nativeAuthor ? std::nullopt : PhysicsActorAuthoring::Capture(actor);
        if (!binding.nativeAuthor && !captured)
            return nullptr;
        const auto *author = binding.nativeAuthor ? binding.nativeAuthor.get() : &*captured;
        const auto *body = author->body && author->body->articulation
                               ? dynamic_cast<const ArticulationBody *>(actor.rigidbody)
                               : nullptr;
        if (body) {
            if (!captured)
                captured.emplace(*author);
            auto &drive = *captured->body->articulation;
            drive.stiffness = body->GetStiffness();
            drive.damping = body->GetDamping();
            drive.targetPosition = body->GetTargetPosition();
            if (drive.RefreshBind(*body))
                binding.nativeAuthor = std::make_shared<PhysicsActorAuthoring>(*captured);
            author = &*captured;
        }
        const float authorGravity = author->body ? author->body->gravityFactor : 1.0f;
        const bool canCacheCapture = !captured && binding.nativeAuthor.get() == author;
        auto bodyTarget = author->body ? author->body->target : PhysicsTargetReference{};
        if (canCacheCapture && binding.cachedGpuCapture && binding.cachedGpuCapture->author == author &&
            binding.cachedGpuCapture->shapeRevision == binding.stagedShapeRevision &&
            binding.cachedGpuCapture->gravityFactor == authorGravity) {
            const auto &cached = binding.cachedGpuCapture->capture;
            bodies.push_back({id, binding.stagedShapeRevision, binding.actor, cached.surfaces, std::move(bodyTarget)});
            auto &dstActor = actors.emplace_back(cached.actor);
            if (binding.staticModel) {
                dstActor.position = binding.staticModel->position;
                dstActor.rotation = binding.staticModel->rotation;
            }
        } else {
            auto prepared = PrepareInxPhyGpuSceneActor(*author);
            if (canCacheCapture) {
                // Only the compound/decorator traversal depends on subshape paths. These
                // authored shapes are immutable for the lifetime of this shape revision.
                const auto type = author->shape->GetSubType();
                if (type == JPH::EShapeSubType::StaticCompound || type == JPH::EShapeSubType::RotatedTranslated) {
                    prepared.actor.localLeaves =
                        std::make_shared<const std::vector<PhysicsShapeLeaf>>(CollectPhysicsShapeLeaves(
                            *author->shape, static_cast<uint32_t>(prepared.actor.colliders.size())));
                }
                binding.cachedGpuCapture = std::make_shared<CachedGpuActorCapture>(
                    CachedGpuActorCapture{author, binding.stagedShapeRevision, authorGravity, prepared});
            } else {
                binding.cachedGpuCapture.reset();
            }
            if (binding.staticModel) {
                prepared.actor.position = binding.staticModel->position;
                prepared.actor.rotation = binding.staticModel->rotation;
            }
            bodies.push_back(
                {id, binding.stagedShapeRevision, binding.actor, std::move(prepared.surfaces), std::move(bodyTarget)});
            actors.push_back(std::move(prepared.actor));
        }
    }

    std::vector<InxPhyGpuTopologyJoint> joints;
    const auto residentTransform = [&](uint32_t body) -> const Transform * {
        const auto binding = domain.bodyActors.find(body);
        if (binding == domain.bodyActors.end())
            return nullptr;
        const auto &actor = store.GetActor(binding->second.actor);
        return actor.bodyInBroadphase && !actor.sceneSuspended ? actor.owner->GetTransform() : nullptr;
    };
    const auto bakeAnchor = [](const Transform *transform, const glm::vec3 &anchor) {
        return glm::conjugate(transform->GetWorldRotation()) * transform->TransformVector(anchor);
    };
    joints.reserve(domain.gpuJointAuthors.size());
    for (const auto &[id, joint] : domain.gpuJointAuthors) {
        const auto *owner = residentTransform(joint.ownerBody);
        const auto *connected = residentTransform(joint.connectedBody);
        if (!owner || (joint.connectedBody != NoModelIndex && !connected))
            continue;
        auto &candidate = joints.emplace_back(
            InxPhyGpuTopologyJoint{id, joint.ownerBody, joint.connectedBody, bakeAnchor(owner, joint.ownerLocalAnchor),
                                   joint.ownerLocalAnchor, joint.enableCollision, joint.settings, joint.poseTarget,
                                   joint.reactionSettings.breakForce, joint.reactionSettings.breakTorque,
                                   joint.reactionSettings.reportReaction, joint.owner->OwningJoint().IsBroken()});
        if (auto *distance = std::get_if<InxPhyGpuSceneDistance>(&candidate.settings); distance && connected)
            distance->connectedAnchor = bakeAnchor(connected, distance->localAnchor);
    }

    return std::make_unique<InxPhyGpuSceneSetup>(BuildInxPhyGpuSceneSetup(
        identity, std::move(bodies), actors, std::move(joints), *CaptureColliderPairs(domain, true),
        EngineConfig::Get().physicsSpeculativeContactDistance, previous));
}

void PhysicsWorld::SetContactEventStreamEnabled(bool enabled, bool includeTriggers)
{
    RequireOwnerThread();
    auto &domain = CurrentDomain();
    domain.contactEventStreamEnabled = enabled;
    domain.contactIncludeTriggers = includeTriggers;
}
void PhysicsWorld::SetContactImpulseStreamEnabled(bool enabled)
{
    RequireOwnerThread();
    CurrentDomain().contactImpulseStreamEnabled = enabled;
}
const std::vector<ContactEvent> &PhysicsWorld::GetContactEvents() const
{
    RequireOwnerThread();
    return CurrentDomain().contacts.Events();
}
const std::vector<ContactImpulse> &PhysicsWorld::GetContactImpulses() const
{
    RequireOwnerThread();
    return CurrentDomain().contacts.Impulses();
}
ContactStreamIdentity PhysicsWorld::GetContactStreamIdentity() const
{
    RequireOwnerThread();
    const auto &batch = CurrentDomain().contacts.batch;
    return batch ? batch->identity : ContactStreamIdentity{};
}
size_t PhysicsWorld::DispatchContactEvents()
{
    RequireOwnerThread();
    auto &domain = CurrentDomain();
    const auto state = SceneManager::Instance().GetSimulationState();
    const auto count = domain.contacts.Dispatch(domain.owner);
    if (!domain.jointBreakDeliveries.empty() && SceneManager::Instance().GetSimulationState() == state)
        domain.DispatchJointBreaks();
    return count;
}
void PhysicsWorld::RefreshBodyTriggerState(uint32_t id)
{
    RefreshBodyLayers(id);
}
std::shared_ptr<const PhysicsColliderPairs> PhysicsWorld::CaptureColliderPairs(PhysicsDomain &domain,
                                                                               bool userOnly) const
{
    if (!userOnly && domain.colliderPairSnapshot)
        return domain.colliderPairSnapshot;
    auto pairs = std::make_shared<PhysicsColliderPairs>();
    pairs->reserve(domain.colliderPairs.size());
    for (const auto &[key, value] : domain.colliderPairs)
        if (userOnly ? value.user : (value.user || !value.owners.empty()))
            pairs->push_back(key);
    if (!userOnly)
        domain.colliderPairSnapshot = pairs;
    return pairs;
}
void PhysicsWorld::InvalidateColliderPairSnapshot(PhysicsDomain &domain) const
{
    domain.colliderPairSnapshot.reset();
    domain.MarkInxPhyGpuTopology();
    if (domain.cpuControl) {
        const WorldExecutionScope ownerScope(&domain.owner);
        SceneManager::Instance().RequestPausedAuthorPresentation();
    }
}

void PhysicsWorld::SetColliderPairIgnored(Collider *a, Collider *b, bool ignored)
{
    RequireOwnerThread();
    if (!a || !b || a == b || a->IsDestroyed() || b->IsDestroyed() || a->IsBeingDestroyed() || b->IsBeingDestroyed())
        throw std::invalid_argument("Collision policy requires two distinct live Colliders");
    auto &domain = DomainForComponent(*a);
    if (&domain != &DomainForComponent(*b) || domain.retiring)
        throw std::invalid_argument("Collision policy endpoints must belong to one live RuntimeWorld");
    auto first = std::make_pair(a->GetComponentID(), a->GetLifetimeGeneration());
    auto second = std::make_pair(b->GetComponentID(), b->GetLifetimeGeneration());
    if (second < first)
        std::swap(first, second);
    const PhysicsColliderPair key{first.first, first.second, second.first, second.second};
    const auto found = domain.colliderPairs.find(key);
    if ((found != domain.colliderPairs.end() && found->second.user) == ignored)
        return;
    auto &policy = domain.colliderPairs[key];
    const bool wasIgnored = policy.user || !policy.owners.empty();
    policy.user = ignored;
    if (ignored) {
        auto &store = *domain.owner.stores.physics;
        store.GetCollider(a->GetECSHandle()).collisionPolicyWorld = &domain.owner;
        store.GetCollider(b->GetECSHandle()).collisionPolicyWorld = &domain.owner;
    }
    const bool isIgnored = policy.user || !policy.owners.empty();
    if (!isIgnored)
        domain.colliderPairs.erase(key);
    if (wasIgnored != isIgnored)
        InvalidateColliderPairSnapshot(domain);
    if (wasIgnored && !isIgnored && domain.UsesGpu()) {
        const auto &store = *domain.owner.stores.physics;
        const auto actorA = store.GetCollider(a->GetECSHandle()).actorHandle;
        const auto actorB = store.GetCollider(b->GetECSHandle()).actorHandle;
        const auto wake = [&](PhysicsActorHandle actor) {
            if (store.IsValid(actor)) {
                const auto id = store.GetActor(actor).bodyId;
                if (id != UINT32_MAX)
                    ActivateBody(id);
            }
        };
        wake(actorA);
        if (actorB != actorA)
            wake(actorB);
    }
}
void PhysicsWorld::AcquireColliderPairOwner(Collider *a, Collider *b, const Component &owner)
{
    RequireOwnerThread();
    if (!a || !b || a == b || a->IsDestroyed() || b->IsDestroyed() || a->IsBeingDestroyed() || b->IsBeingDestroyed())
        throw std::invalid_argument("Collision policy requires two distinct live Colliders");
    auto &domain = DomainForComponent(*a);
    if (&domain != &DomainForComponent(*b) || domain.retiring)
        throw std::invalid_argument("Collision policy endpoints must belong to one live RuntimeWorld");
    if (owner.IsDestroyed() || owner.IsBeingDestroyed() || &DomainForComponent(owner) != &domain)
        throw std::invalid_argument("Collision policy owner must be live in the endpoint RuntimeWorld");
    auto first = std::make_pair(a->GetComponentID(), a->GetLifetimeGeneration());
    auto second = std::make_pair(b->GetComponentID(), b->GetLifetimeGeneration());
    if (second < first)
        std::swap(first, second);
    const PhysicsColliderPair key{first.first, first.second, second.first, second.second};
    const std::array<uint64_t, 2> token{owner.GetComponentID(), owner.GetLifetimeGeneration()};
    auto &policy = domain.colliderPairs[key];
    const bool wasIgnored = policy.user || !policy.owners.empty();
    if (!policy.owners.insert(token).second)
        return;
    auto &store = *domain.owner.stores.physics;
    store.GetCollider(a->GetECSHandle()).collisionPolicyWorld = &domain.owner;
    store.GetCollider(b->GetECSHandle()).collisionPolicyWorld = &domain.owner;
    if (!wasIgnored)
        InvalidateColliderPairSnapshot(domain);
}
void PhysicsWorld::ReleaseColliderPairOwner(PhysicsDomain &domain, const std::array<uint64_t, 2> &ownerIdentity)
{
    RequireOwnerThread();
    // The assembly owner retains this domain and lifetime token from acquisition.
    // Teardown need not retain a Component, Scene link, or either endpoint.
    bool changed = false;
    for (auto it = domain.colliderPairs.begin(); it != domain.colliderPairs.end();) {
        auto &policy = it->second;
        if (!policy.owners.erase(ownerIdentity)) {
            ++it;
            continue;
        }
        if (!policy.user && policy.owners.empty()) {
            it = domain.colliderPairs.erase(it);
            changed = true;
        } else
            ++it;
    }
    if (changed)
        InvalidateColliderPairSnapshot(domain);
}
bool PhysicsWorld::GetColliderPairIgnored(const Collider *a, const Collider *b) const
{
    RequireOwnerThread();
    if (!a || !b || a == b || a->IsDestroyed() || b->IsDestroyed() || a->IsBeingDestroyed() || b->IsBeingDestroyed())
        throw std::invalid_argument("Collision policy requires two distinct live Colliders");
    auto &domain = DomainForComponent(*a);
    if (&domain != &DomainForComponent(*b))
        throw std::invalid_argument("Collision policy endpoints must belong to one RuntimeWorld");
    auto first = std::make_pair(a->GetComponentID(), a->GetLifetimeGeneration());
    auto second = std::make_pair(b->GetComponentID(), b->GetLifetimeGeneration());
    if (second < first)
        std::swap(first, second);
    const auto found = domain.colliderPairs.find({first.first, first.second, second.first, second.second});
    return found != domain.colliderPairs.end() && (found->second.user || !found->second.owners.empty());
}
void PhysicsWorld::RemoveIgnoredPairsForCollider(const Collider *collider)
{
    RequireOwnerThread();
    if (!collider)
        return;
    const auto *obj = collider->GetGameObject();
    auto *ownerWorld = (obj && obj->GetScene()) ? obj->GetScene()->GetRuntimeWorld() : nullptr;
    auto &store = ownerWorld ? *ownerWorld->stores.physics : PhysicsECSStore::Instance();
    const auto handle = collider->GetECSHandle();
    if (!store.IsValid(handle))
        return;
    auto &data = store.GetCollider(handle);
    auto *world = data.collisionPolicyWorld;
    if (!world)
        return; // Unregistered staging never acquired a policy domain.
    auto &domain = *world->physics;
    data.collisionPolicyWorld = nullptr;
    bool changed = false;
    const auto id = collider->GetComponentID(), generation = collider->GetLifetimeGeneration();
    for (auto it = domain.colliderPairs.begin(); it != domain.colliderPairs.end();) {
        const auto &k = it->first;
        if ((k[0] == id && k[1] == generation) || (k[2] == id && k[3] == generation)) {
            it = domain.colliderPairs.erase(it);
            changed = true;
        } else
            ++it;
    }
    if (changed)
        InvalidateColliderPairSnapshot(domain);
}
void PhysicsWorld::RestoreColliderPairs(RuntimeWorld &world, const PhysicsColliderPairs &source,
                                        const std::unordered_map<uint64_t, uint64_t> &remap)
{
    RequireOwnerThread();
    auto &domain = *world.physics;
    for (const auto &pair : source) {
        const auto a = remap.find(pair[0]), b = remap.find(pair[2]);
        if (a == remap.end() || b == remap.end())
            continue;
        auto *first = dynamic_cast<Collider *>(Component::FindByComponentId(a->second));
        auto *second = dynamic_cast<Collider *>(Component::FindByComponentId(b->second));
        if (!first || !second || &DomainForComponent(*first) != &domain || &DomainForComponent(*second) != &domain)
            throw std::logic_error("Cloned collision policy endpoint differs from its preparing World");
        SetColliderPairIgnored(first, second, true);
    }
}

void PhysicsWorld::RequireGpuCommandOwner(PhysicsDomain &domain) const
{
    RequireHealthyStep(domain);
    if (domain.retiring)
        throw std::logic_error("Cannot submit a physics command to a retiring world");
}

PhysicsTargetSource PhysicsWorld::QueueGpuBodyCommand(PhysicsDomain &domain, const PhysicsBodyCommand &command,
                                                      const PhysicsTargetAuthor *author)
{
    RequireGpuCommandOwner(domain);
    const auto *move = std::get_if<PhysicsBodyCommand::KinematicMove>(&command.operation);
    const bool poseOnly =
        std::holds_alternative<PhysicsBodyCommand::Pose>(command.operation) || (move && move->temporaryStatic);
    ValidateArticulationCartesianCommand(ActorForBody(command.bodyId), poseOnly);
    PhysicsTargetSource source;
    if (author) {
        auto &batch = domain.gpuTargetAuthors;
        if (!batch)
            batch = std::make_shared<PhysicsTargetBatch>();
        if (batch->records.size() == UINT32_MAX)
            throw std::length_error("GPU physics author command source batch exceeds its index range");
        const auto index = static_cast<uint32_t>(batch->records.size());
        batch->records.push_back(*author);
        source = {batch, index};
    }
    domain.gpuBodyCommands.push_back({domain.owner.id, command, source});
    domain.RequestInxPhyGpuAuthorPresentation();
    return source;
}

PhysicsTargetSource PhysicsWorld::QueueKinematicBodyCommand(uint32_t id, const PhysicsBodyCommand::KinematicMove &move,
                                                            const PhysicsTargetAuthor *author)
{
    RequireOwnerThread();
    if (!std::isfinite(move.duration) || move.duration <= 0 || !std::isfinite(move.maxSpeed) || move.maxSpeed < 0)
        throw std::invalid_argument("Physics movement requires a positive duration and nonnegative speed limit");
    auto &domain = DomainForBody(id);
    const auto backend = domain.bodyActors.at(id).backend;
    if (backend == Backend::StaticBoundary)
        throw std::logic_error("Kinematic movement requires an admitted Rigidbody");
    (void)KinematicBody(ActorForBody(id));
    if (backend == Backend::Cpu) {
        JoltCpuControl::KinematicMove native{std::nullopt, std::nullopt, move.duration, move.maxSpeed};
        if (move.position)
            native.position = CpuPosition(Vector(*move.position));
        if (move.rotation)
            native.rotation = CpuRotation(Rotation(*move.rotation));
        return domain.cpuControl->QueueMove(id, std::move(native), author);
    }
    return QueueGpuBodyCommand(domain, {id, move}, author);
}
void PhysicsWorld::MoveBodyKinematic(uint32_t id, const glm::vec3 &position, const glm::quat &rotation, float dt,
                                     float maxSpeed)
{
    (void)QueueKinematicBodyCommand(id, {position, rotation, dt, maxSpeed});
}
void PhysicsWorld::MoveBodyKinematicPosition(uint32_t id, const glm::vec3 &position, float dt)
{
    (void)QueueKinematicBodyCommand(id, {position, std::nullopt, dt});
}
void PhysicsWorld::MoveBodyKinematicRotation(uint32_t id, const glm::quat &rotation, float dt)
{
    (void)QueueKinematicBodyCommand(id, {std::nullopt, rotation, dt});
}
PhysicsTargetSource PhysicsWorld::MoveBodyKinematicAuthored(uint32_t id, const glm::vec3 &position,
                                                            const glm::quat &rotation, uint32_t channels, float dt,
                                                            float maxSpeed,
                                                            const std::array<uint64_t, 2> &authoredRevision)
{
    RequireOwnerThread();
    auto &body = KinematicBody(ActorForBody(id));
    constexpr uint32_t positionChannel = static_cast<uint32_t>(PhysicsTargetChannels::Position);
    constexpr uint32_t rotationChannel = static_cast<uint32_t>(PhysicsTargetChannels::Rotation);
    if (channels == 0 || (channels & ~(positionChannel | rotationChannel)) != 0)
        throw std::invalid_argument("Authored kinematic movement requires position or rotation channels");
    PhysicsTargetAuthor author;
    author.rigidbody = PhysicsTargetReference(&body);
    author.ownerTransform = PhysicsTargetReference(body.GetGameObject()->GetTransform());
    author.bodyId = id;
    author.positionRevision = authoredRevision[0];
    author.rotationRevision = authoredRevision[1];
    author.channels = static_cast<uint8_t>(channels);
    return QueueKinematicBodyCommand(id,
                                     {channels & positionChannel ? std::make_optional(position) : std::nullopt,
                                      channels & rotationChannel ? std::make_optional(rotation) : std::nullopt, dt,
                                      maxSpeed},
                                     &author);
}
void PhysicsWorld::RecordStaticPose(PhysicsDomain &domain, uint32_t id, const glm::vec3 *position,
                                    const glm::quat *rotation, bool cancelMove)
{
    const auto &entry = domain.bodyActors.at(id);
    if (!entry.staticModel)
        return;
    auto &model = *entry.staticModel;
    if (position) {
        model.position = *position;
        ++model.positionRevision;
    }
    if (rotation) {
        model.rotation = *rotation;
        ++model.rotationRevision;
    }
    if (cancelMove)
        domain.pendingStaticMoves.erase(id);
}

void PhysicsWorld::QueueStaticFixedMoves(PhysicsDomain &domain)
{
    // The authored pose and temporary drive belong to the same fixed step.
    for (auto &[id, move] : domain.pendingStaticMoves) {
        const auto &entry = domain.bodyActors.at(id);
        if (move.queued || !entry.stagedOn || !entry.staticResident || !entry.staticModel ||
            entry.staticModel != move.model.lock())
            continue;
        if (entry.HasCpuBody()) {
            domain.cpuControl->QueueTemporaryStaticMove(id, CpuPosition(Vector(move.position)),
                                                        CpuRotation(Rotation(move.rotation)), domain.admittedDeltaTime,
                                                        kMaxTransformDriveSpeed);
        } else {
            QueueGpuBodyCommand(
                domain, {id, PhysicsBodyCommand::KinematicMove{move.position, move.rotation, domain.admittedDeltaTime,
                                                               kMaxTransformDriveSpeed, true}});
        }
        move.queued = true;
    }
}

void PhysicsWorld::SealStaticFixedMoves(PhysicsDomain &domain)
{
    domain.admittedStaticMoves.reserve(domain.pendingStaticMoves.size());
    for (auto it = domain.pendingStaticMoves.begin(); it != domain.pendingStaticMoves.end();) {
        const auto id = it->first;
        auto &move = it->second;
        const auto model = move.model.lock();
        if (!model || domain.bodyActors.at(id).staticModel != model) {
            it = domain.pendingStaticMoves.erase(it);
            continue;
        }
        if (!move.queued) {
            ++it;
            continue;
        }
        move.positionRevision = model->positionRevision;
        move.rotationRevision = model->rotationRevision;
        domain.admittedStaticMoves.emplace_back(id, move);
        it = domain.pendingStaticMoves.erase(it);
    }
}

void PhysicsWorld::AcceptStaticFixedMoves(PhysicsDomain &domain)
{
    for (const auto &[id, move] : domain.admittedStaticMoves) {
        const auto found = domain.bodyActors.find(id);
        const auto model = move.model.lock();
        if (found == domain.bodyActors.end() || !model || found->second.staticModel != model)
            continue;
        // Full-duration, unconstrained static drives reach this ordered
        // endpoint. A newer queued teleport wins only the channels it wrote.
        if (model->positionRevision == move.positionRevision)
            model->position = move.position;
        if (model->rotationRevision == move.rotationRevision)
            model->rotation = move.rotation;
    }
    domain.admittedStaticMoves.clear();
}

void PhysicsWorld::MoveStaticBodyWithVelocity(uint32_t id, const glm::vec3 &position, const glm::quat &rotation,
                                              float dt)
{
    RequireOwnerThread();
    auto &domain = DomainForBody(id);
    const auto &actor = ActorForBody(id);
    if (actor.rigidbody && actor.rigidbody->IsEnabled() && !NeedsBodyBindingChange(actor))
        throw std::logic_error("Static movement requires a collider-only physics actor");
    if (!std::isfinite(dt) || dt <= 0)
        throw std::invalid_argument("Physics movement requires a positive duration");
    const auto p = Vector(position);
    const auto q = Rotation(rotation);
    const glm::quat targetRotation{q.w, q.x, q.y, q.z};
    const auto &entry = domain.bodyActors.at(id);
    if (entry.staticModel) {
        domain.pendingStaticMoves.insert_or_assign(
            id, PhysicsDomain::StaticMove{position, targetRotation, entry.staticModel});
        return;
    }
    if (entry.HasCpuBody())
        domain.cpuControl->QueueTemporaryStaticMove(id, CpuPosition(p), CpuRotation(q), dt, kMaxTransformDriveSpeed);
    if (!entry.HasGpuBody())
        return;
    QueueGpuBodyCommand(
        domain, {id, PhysicsBodyCommand::KinematicMove{position, targetRotation, dt, kMaxTransformDriveSpeed, true}});
}
bool PhysicsWorld::IsBodySleeping(uint32_t id) const
{
    RequireOwnerThread();
    auto &domain = DomainForBody(id);
    if (domain.bodyActors.at(id).backend == Backend::StaticBoundary)
        return true;
    bool sleeping = false;
    (void)ReadMotionState(domain, id, PhysicsStateFields::None, &sleeping);
    return sleeping;
}
void PhysicsWorld::ActivateBody(uint32_t id)
{
    RequireOwnerThread();
    auto &domain = DomainForBody(id);
    const auto backend = domain.bodyActors.at(id).backend;
    if (backend == Backend::StaticBoundary)
        return;
    if (backend == Backend::Cpu) {
        domain.cpuControl->Queue(id, JoltCpuControl::Awake{true});
        return;
    }
    QueueGpuBodyCommand(domain, {id, PhysicsBodyCommand::Activity{true}});
}
void PhysicsWorld::DeactivateBody(uint32_t id)
{
    RequireOwnerThread();
    auto &domain = DomainForBody(id);
    const auto backend = domain.bodyActors.at(id).backend;
    if (backend == Backend::StaticBoundary)
        return;
    if (backend == Backend::Cpu) {
        domain.cpuControl->Queue(id, JoltCpuControl::Awake{false});
        return;
    }
    QueueGpuBodyCommand(domain, {id, PhysicsBodyCommand::Activity{false}});
}

} // namespace infernux
