#include <Jolt/Jolt.h>
#include <Jolt/Physics/Collision/Shape/EmptyShape.h>
#include <Jolt/Physics/Collision/Shape/OffsetCenterOfMassShape.h>
#include <Jolt/Physics/Collision/Shape/RotatedTranslatedShape.h>
#include <Jolt/Physics/Collision/Shape/StaticCompoundShape.h>

#include "../ArticulationBody.h"
#include "../Collider.h"
#include "../GameObject.h"
#include "../MeshCollider.h"
#include "../Rigidbody.h"
#include "../RuntimeWorld.h"
#include "../SceneManager.h"
#include "../TagLayerManager.h"
#include "../Transform.h"
#include "../TransformECSStore.h"
#include "JoltCpuScene.h"
#include "PhysicsDomain.h"
#include "PhysicsECSStore.h"
#include "PhysicsShapeAuthoring.h"
#include "PhysicsWorld.h"
#include "core/config/EngineConfig.h"
#include "inxphygpu/InxPhyGpuSceneModel.h"

#include <algorithm>
#include <iterator>
#include <stdexcept>
#include <unordered_map>
#include <unordered_set>
#include <utility>

namespace infernux
{
namespace
{
PhysicsActorData *FindActorBinding(PhysicsECSStore &store, PhysicsActorHandle handle, uint32_t bodyId) noexcept
{
    if (bodyId == UINT32_MAX || !store.IsValid(handle))
        return nullptr;
    auto &actor = store.GetActor(handle);
    return actor.bodyId == bodyId ? &actor : nullptr;
}
} // namespace

PhysicsActorPublication PhysicsActorPublication::Capture(const PhysicsActorData &actor,
                                                         const std::vector<Collider *> &members, const Rigidbody *body)
{
    PhysicsActorPublication result;
    result.colliderCenters.reserve(actor.colliders.size());
    for (const auto *collider : actor.colliders)
        if (collider)
            result.colliderCenters.push_back({collider->GetECSHandle(), collider->GetCenterInRigidSpace()});
    for (const auto *member : members)
        if (const auto *mesh = dynamic_cast<const MeshCollider *>(member))
            result.meshPublications.push_back({mesh->GetECSHandle(), mesh->CaptureCookedGeometry()});
    if (body) {
        result.rigidbody = body->GetECSHandle();
        result.rigidbodyComponentId = body->GetComponentID();
        const auto &data = PhysicsECSStore::Instance().GetRigidbody(result.rigidbody);
        if (data.hasLinearVelocity)
            result.linearVelocity = data.linearVelocity;
        if (data.hasAngularVelocity)
            result.angularVelocity = data.angularVelocity;
    }
    return result;
}

void PhysicsActorPublication::AcceptGeometry(PhysicsActorHandle handle, uint32_t bodyId,
                                             uint64_t shapeRevision) const noexcept
{
    auto &store = PhysicsECSStore::Instance();
    auto *actor = FindActorBinding(store, handle, bodyId);
    if (!actor)
        return;
    if (sharedGeometryRevision && *sharedGeometryRevision < actor->shapeRevision)
        return;
    actor->shapeRevision = sharedGeometryRevision.value_or(shapeRevision);
    for (const auto &center : colliderCenters)
        if (store.IsValid(center.collider)) {
            auto &collider = store.GetCollider(center.collider);
            if (collider.actorHandle == handle)
                collider.publishedRigidCenter = center.center;
        }
    for (const auto &publication : meshPublications)
        if (store.IsValid(publication.collider)) {
            auto &collider = store.GetCollider(publication.collider);
            if (collider.actorHandle == handle)
                static_cast<MeshCollider *>(collider.owner)->PublishCookedGeometry(publication.geometry);
        }
}

void PhysicsActorPublication::ConsumeInitialVelocities(PhysicsActorHandle handle, uint32_t bodyId) const noexcept
{
    auto &store = PhysicsECSStore::Instance();
    if (!FindActorBinding(store, handle, bodyId) || !store.IsValid(rigidbody))
        return;
    auto &data = store.GetRigidbody(rigidbody);
    if (data.actorHandle != handle)
        return;
    if (linearVelocity && data.hasLinearVelocity && data.linearVelocity == *linearVelocity)
        data.hasLinearVelocity = false;
    if (angularVelocity && data.hasAngularVelocity && data.angularVelocity == *angularVelocity)
        data.hasAngularVelocity = false;
}

namespace
{
const JPH::RefConst<JPH::Shape> &SharedEmptyShape()
{
    (void)PhysicsWorld::Instance();
    static const JPH::RefConst<JPH::Shape> s_empty(new JPH::EmptyShape());
    return s_empty;
}

const Rigidbody *ActiveRigidbody(const PhysicsActorData &actor)
{
    return actor.rigidbody && actor.rigidbody->IsEnabled() ? actor.rigidbody : nullptr;
}

JPH::RefConst<JPH::Shape> BuildShape(const PhysicsActorData &actor, const Rigidbody *body,
                                     const glm::vec3 &actorPosition, const glm::quat &actorRotation,
                                     const glm::vec3 &actorScale, std::vector<Collider *> *members)
{
    auto *go = actor.owner;
    const auto inverseRotation = glm::inverse(actorRotation);
    std::vector<std::pair<Collider *, JPH::RefConst<JPH::Shape>>> childShapes;
    const auto &colliders = actor.colliders;
    childShapes.reserve(colliders.size());
    bool complete = true;

    for (auto *col : colliders) {
        if (!col || col->IsBeingDestroyed() || !col->IsEnabled() || !col->GetGameObject()->IsActiveInHierarchy()) {
            continue;
        }

        auto child = col->CreateJoltShape();
        if (child) {
            if (child->GetSubType() == JPH::EShapeSubType::Empty)
                continue; // Empty children have no geometry or compound mass.
            if (col->GetGameObject() != go) {
                const auto *childTransform = col->GetGameObject()->GetTransform();
                const auto position = inverseRotation * (childTransform->GetPosition() - actorPosition);
                const auto rotation = glm::normalize(inverseRotation * childTransform->GetWorldRotation());
                // Each primitive already bakes world scale. Only the rigid
                // relative pose belongs here; a full inverse matrix scales twice.
                child =
                    new JPH::RotatedTranslatedShape(JPH::Vec3(position.x, position.y, position.z),
                                                    JPH::Quat(rotation.x, rotation.y, rotation.z, rotation.w), child);
            }
            childShapes.emplace_back(col, std::move(child));
        } else {
            // A pending or rejected child must not silently disappear from
            // a replacement compound. Visit every child to start its cook.
            complete = false;
        }
    }

    if (!complete)
        return nullptr;

    if (members) {
        members->reserve(childShapes.size());
        for (const auto &child : childShapes)
            members->push_back(child.first);
    }

    JPH::RefConst<JPH::Shape> shape;
    if (childShapes.empty()) {
        shape = SharedEmptyShape();
    } else if (childShapes.size() == 1) {
        shape = childShapes.front().second;
    } else {
        JPH::StaticCompoundShapeSettings compoundSettings;
        for (size_t i = 0; i < childShapes.size(); ++i) {
            compoundSettings.AddShape(JPH::Vec3::sZero(), JPH::Quat::sIdentity(), childShapes[i].second,
                                      static_cast<uint32_t>(i));
        }
        auto result = compoundSettings.Create();
        if (result.HasError())
            return nullptr;
        shape = result.Get();
    }
    if (body) {
        if (const auto &properties = body->GetAuthoredMassProperties()) {
            const auto center = properties->center * actorScale;
            const JPH::Vec3 offset = JPH::Vec3(center.x, center.y, center.z) - shape->GetCenterOfMass();
            shape = new JPH::OffsetCenterOfMassShape(shape, offset);
        }
    }
    return shape;
}
} // namespace

JPH::RefConst<JPH::Shape> BuildActorShape(const PhysicsActorData &actor)
{
    const auto *transform = actor.owner->GetTransform();
    return BuildShape(actor, ActiveRigidbody(actor), transform->GetPosition(), transform->GetWorldRotation(),
                      transform->GetWorldScale(), nullptr);
}

bool PhysicsArticulationAuthoring::RefreshBind(const ArticulationBody &body)
{
    const auto *parentBody = body.FindParentArticulationBody();
    const auto *parent = parentBody ? parentBody->GetGameObject() : nullptr;
    const auto parentId = parent ? parent->GetID() : 0u;
    const bool immovable = !parent && body.IsImmovable();
    bool changed = parentObjectId != parentId || immovableRoot != immovable;
    parentObjectId = parentId;
    immovableRoot = immovable;
    if (!parent) {
        m_bindFrames.reset();
        bind = {};
        return changed;
    }

    const auto *previous = m_bindFrames.get();
    std::vector<BindFrame> frames;
    if (previous)
        frames.reserve(previous->size());
    glm::vec3 offset(0.0f);
    glm::quat parentRotation(1.0f, 0.0f, 0.0f, 0.0f), localRotation = parentRotation;
    bool reachedParent = false;
    for (const auto *node = body.GetGameObject(); node; node = node->GetParent()) {
        const auto *transform = node->GetTransform();
        const auto id = transform->GetComponentID();
        const auto generation = transform->GetLifetimeGeneration();
        const auto revision = transform->Store().GetAuthoredPoseRevision(transform->GetECSHandle());
        const auto scale = transform->GetLocalScale();
        const BindFrame *old = nullptr;
        if (previous) {
            const auto index = frames.size();
            if (index < previous->size() && (*previous)[index].Matches(id, generation)) {
                old = &(*previous)[index];
            } else {
                changed = true;
                const auto found = std::find_if(previous->begin(), previous->end(),
                                                [&](const BindFrame &frame) { return frame.Matches(id, generation); });
                if (found != previous->end())
                    old = &*found;
            }
        }
        // Reading a solver pose can overwrite local Transform channels without authoring them.
        const bool samePosition = old && old->revision[0] == revision[0];
        const bool sameRotation = old && old->revision[1] == revision[1];
        const auto position = samePosition ? old->position : transform->GetLocalPosition();
        const auto rotation = sameRotation ? old->rotation : transform->GetLocalRotation();
        const bool sameScale = old && old->scale == scale;
        changed = changed || !samePosition || !sameRotation || !sameScale;
        frames.push_back({id, generation, revision, position, scale, rotation});

        reachedParent = reachedParent || node == parent;
        offset = rotation * (offset * scale);
        if (reachedParent) {
            parentRotation = rotation * parentRotation;
        } else {
            offset += position;
            localRotation = rotation * localRotation;
        }
    }
    if (previous && !changed && frames.size() == previous->size())
        return false;

    bind = {glm::conjugate(glm::normalize(parentRotation)) * offset, glm::normalize(localRotation)};
    m_bindFrames = std::make_shared<const std::vector<BindFrame>>(std::move(frames));
    return true;
}

std::optional<PhysicsActorAuthoring> PhysicsActorAuthoring::Capture(const PhysicsActorData &actor,
                                                                    const PhysicsActorAuthoring *previous)
{
    const auto *transform = actor.owner->GetTransform();
    TransformECSStore::PhysicsPoseReadScope authoring(transform->Store());
    PhysicsActorAuthoring result{};
    result.position = transform->GetPosition();
    result.rotation = transform->GetWorldRotation();
    result.scale = transform->GetWorldScale();
    result.objectId = actor.owner->GetID();
    result.objectLayer = actor.owner->GetLayer();

    const auto *body = ActiveRigidbody(actor);
    std::vector<Collider *> members;
    result.shape = BuildShape(actor, body, result.position, result.rotation, result.scale, &members);
    if (!result.shape)
        return std::nullopt;

    auto &layers = TagLayerManager::Instance();
    result.surfaces.reserve(members.size());
    for (const auto *collider : members) {
        const auto *object = collider->GetGameObject();
        const auto layer = object->GetLayer();
        result.surfaces.push_back({PhysicsTargetReference(collider), collider->GetComponentID(),
                                   collider->GetLifetimeGeneration(), static_cast<uint32_t>(layer),
                                   layers.GetLayerCollisionMask(layer), collider->GetFriction(),
                                   collider->GetBounciness(), collider->GetFrictionCombine(),
                                   collider->GetBounceCombine(), collider->IsTrigger(), object->GetID()});
    }
    if (body) {
        result.body = PhysicsRigidbodyAuthoring{PhysicsTargetReference(body),
                                                std::nullopt,
                                                body->GetConstraints(),
                                                body->GetCollisionDetectionMode(),
                                                body->GetDrag(),
                                                body->GetAngularDrag(),
                                                body->GetMaxLinearVelocity(),
                                                body->GetMaxAngularVelocity(),
                                                body->IsKinematic(),
                                                body->GetUseGravity() ? 1.0f : 0.0f};
        const auto &properties = body->GetAuthoredMassProperties();
        // A prescribed non-convex boundary needs no dynamic inertia.
        if (!result.body->kinematic || properties || !result.shape->MustBeStatic())
            result.body->mass = PrepareBodyMass(result.shape.GetPtr(), body->GetMass(),
                                                properties ? &*properties : nullptr, result.scale);
        if (const auto *art = dynamic_cast<const ArticulationBody *>(body)) {
            PhysicsArticulationAuthoring link{};
            if (previous && previous->body && previous->body->articulation &&
                previous->body->target.GetComponent() == body)
                link = *previous->body->articulation;
            link.RefreshBind(*art);
            link.jointKind = static_cast<uint32_t>(art->GetJointType());
            link.anchor = art->GetAnchorPosition();
            link.axis = art->GetJointAxis();
            link.stiffness = art->GetStiffness();
            link.damping = art->GetDamping();
            link.targetPosition = art->GetTargetPosition();
            link.armature = art->GetArmature();
            link.useLimits = art->GetUseLimits();
            link.lowerLimit = art->GetLowerLimit();
            link.upperLimit = art->GetUpperLimit();
            result.body->articulation = link;
        }
    }
    result.publication = PhysicsActorPublication::Capture(actor, members, body);
    return result;
}

PreparedObjectGraphPhysics PrepareDetachedPhysicsActors(const RuntimeWorld &world,
                                                        const std::vector<GameObject *> &roots,
                                                        const std::vector<GameObject *> &replaced)
{
    const auto &store = *world.stores.physics;
    const std::unordered_set<const GameObject *> retiring(replaced.begin(), replaced.end());
    std::unordered_map<GameObject *, PhysicsActorData> actors;
    const auto includesRetiringCollider = [&](const Collider *collider) {
        return retiring.find(collider->GetGameObject()) != retiring.end();
    };
    const auto actorFor = [&](GameObject *object, Rigidbody *body, bool published = false) -> PhysicsActorData & {
        auto [it, added] = actors.try_emplace(object);
        auto &actor = it->second;
        if (added) {
            actor.owner = object;
            actor.rigidbody = body;
            const auto handle = published ? store.FindActor(object) : PhysicsActorHandle{};
            if (store.IsValid(handle)) {
                const auto &existing = store.GetActor(handle).colliders;
                std::copy_if(existing.begin(), existing.end(), std::back_inserter(actor.colliders),
                             [&](const Collider *collider) { return !includesRetiringCollider(collider); });
            }
        }
        return actor;
    };
    const auto visit = [&](const auto &self, GameObject *object, Rigidbody *inherited, Rigidbody *external) -> void {
        if (!object->IsActive())
            return;
        auto *body = object->GetComponent<Rigidbody>();
        auto *compound = body ? body : inherited;
        if (body && body->IsEnabled())
            (void)actorFor(object, body);
        for (const auto &component : object->GetAllComponents()) {
            auto *collider = dynamic_cast<Collider *>(component.get());
            if (collider && collider->IsEnabled()) {
                auto &actor =
                    actorFor(compound ? compound->GetGameObject() : object, compound, compound && compound == external);
                actor.colliders.push_back(collider);
            }
        }
        for (const auto &child : object->GetChildren())
            self(self, child.get(), compound, external);
    };
    for (auto *root : roots) {
        auto *inherited = PhysicsECSStore::FindAttachedRigidbody(root->GetParent());
        if (inherited && !retiring.empty()) {
            const auto handle = store.FindActor(inherited->GetGameObject());
            if (store.IsValid(handle)) {
                const auto &existing = store.GetActor(handle).colliders;
                if (std::any_of(existing.begin(), existing.end(), includesRetiringCollider))
                    (void)actorFor(inherited->GetGameObject(), inherited, true);
            }
        }
        if (root->IsActiveInHierarchy())
            visit(visit, root, inherited, inherited);
    }

    auto &domain = *world.physics;
    if (!domain.UsesGpu() && !actors.empty()) {
        std::unordered_set<GameObject *> additional;
        store.CollectPendingNewBodyOwners(world, additional);
        for (const auto &entry : actors) {
            auto *owner = entry.first;
            const auto handle = store.FindActor(owner);
            if (!store.IsValid(handle) || store.GetActor(handle).bodyId == UINT32_MAX)
                additional.insert(owner);
        }
        auto resident = domain.bodyIds.size();
        for (auto *object : replaced) {
            additional.erase(object);
            const auto handle = store.FindActor(object);
            if (store.IsValid(handle) && store.GetActor(handle).bodyId != UINT32_MAX)
                --resident;
        }
        const auto limit =
            domain.cpuScene ? domain.cpuScene->BodyLimit() : JoltCpuScene::ResolveBodyLimit(EngineConfig::Get());
        if (additional.size() > limit || resident > limit - additional.size())
            throw std::length_error("ObjectGraph batch exceeds CPU physics body capacity limit");
    }

    using namespace physics::inxphygpu;
    PreparedObjectGraphPhysics prepared;
    prepared.preparesGpuActors =
        domain.UsesGpu() && (!actors.empty() || std::any_of(replaced.begin(), replaced.end(), [&](const auto *object) {
            return store.IsValid(store.FindActor(object));
        }));
    std::vector<InxPhyGpuSceneActor> gpuActors;
    for (const auto &[owner, candidate] : actors) {
        auto author = PhysicsActorAuthoring::Capture(candidate);
        if (!author) {
            bool cooking = false;
            for (const auto *collider : candidate.colliders) {
                if (!collider->IsEnabled() || !collider->GetGameObject()->IsActiveInHierarchy())
                    continue;
                if (const auto *mesh = dynamic_cast<const MeshCollider *>(collider)) {
                    if (!mesh->GetShapeError().empty())
                        throw std::invalid_argument(mesh->GetShapeError());
                    cooking |= mesh->IsCooking();
                }
            }
            if (!cooking || !replaced.empty())
                throw std::runtime_error("ObjectGraph physics geometry is not ready for " + owner->GetName());
        } else if (domain.UsesGpu()) {
            gpuActors.push_back(PrepareInxPhyGpuSceneActor(*author).actor);
        } else {
            const auto handle = store.FindActor(owner);
            if (store.IsValid(handle) && store.GetActor(handle).bodyId != UINT32_MAX)
                continue;
            if (!domain.cpuScene)
                PhysicsWorld::Instance().EnsureCpuReady(domain);
            const auto model =
                PrepareJoltCpuActor(std::move(*author), SceneManager::Instance().IsPhysicsAuthoringWorld(domain.owner));
            prepared.allocations.emplace(owner, JoltCpuScene::ReserveBodyCreation(domain.cpuScene, model));
        }
    }
    if (!gpuActors.empty()) {
        InxPhyGpuWorldInitialState initial;
        (void)BuildInxPhyGpuSceneModel(gpuActors, {}, {}, EngineConfig::Get().physicsSpeculativeContactDistance,
                                       initial);
    }
    return prepared;
}

} // namespace infernux
