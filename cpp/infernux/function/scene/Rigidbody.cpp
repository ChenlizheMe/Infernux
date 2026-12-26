/**
 * @file Rigidbody.cpp
 * @brief Rigidbody component — drives dynamic/kinematic physics simulation.
 *
 * Rigidbody owns the actor and native body. Colliders contribute shapes;
 * removing the last shape does not remove motion state or joint endpoints.
 */

#include "Rigidbody.h"
#include "ArticulationBody.h"
#include "ComponentDocumentValidation.h"

#include "Collider.h"
#include "ComponentFactory.h"
#include "GameObject.h"
#include "MeshCollider.h"
#include "SceneManager.h"
#include "Transform.h"
#include "TransformECSStore.h"
#include "physics/PhysicsECSStore.h"
#include "physics/PhysicsWorld.h"

#include <core/log/InxLog.h>

#include <algorithm>
#include <cmath>
#include <nlohmann/json.hpp>
#include <stdexcept>
#include <string_view>
#include <unordered_set>

namespace infernux
{

namespace
{
void ValidateArticulationCartesianCommand(const Rigidbody &body, bool poseOnly = false)
{
    const auto *articulation = dynamic_cast<const ArticulationBody *>(&body);
    if (!articulation)
        return;
    if (articulation->FindParentArticulationBody())
        throw std::invalid_argument(
            "Rigidbody motion commands do not support ArticulationBody links; use generalized-coordinate APIs");
    if (!poseOnly && articulation->IsImmovable() && !articulation->IsKinematic())
        throw std::invalid_argument("Rigidbody motion commands require a movable ArticulationBody root");
}

static bool RotationChanged(const glm::quat &current, const glm::quat &previous)
{
    // q and -q represent the same orientation. Compare aligned components:
    // 1 - abs(dot(q, previous)) loses small angles to float cancellation, and
    // a 1e-4 dot tolerance silently discards rotations below about 1.6 degrees.
    const glm::quat aligned = glm::dot(current, previous) < 0.0f ? -previous : previous;
    const glm::quat delta = current - aligned;
    constexpr float componentToleranceSquared = 1e-12f;
    return glm::dot(delta, delta) > componentToleranceSquared;
}

static bool IsFinite(const glm::vec3 &value)
{
    return std::isfinite(value.x) && std::isfinite(value.y) && std::isfinite(value.z);
}

static bool IsFiniteRotation(const glm::quat &value)
{
    return std::isfinite(value.w) && std::isfinite(value.x) && std::isfinite(value.y) && std::isfinite(value.z) &&
           glm::dot(value, value) > 1e-12f;
}

static RigidbodyMassProperties ValidateMassProperties(const glm::vec3 &center, const glm::vec3 &moments,
                                                      const glm::quat &rotation)
{
    if (!IsFinite(center) || !IsFinite(moments) || glm::any(glm::lessThanEqual(moments, glm::vec3(0.0f))))
        throw std::invalid_argument("mass properties require a finite center and positive finite principal moments");
    for (int i = 0; i < 3; ++i)
        if (!std::isfinite(1.0f / moments[i]))
            throw std::invalid_argument("principal inverse inertia must be representable");
    const double largest = std::max({double(moments.x), double(moments.y), double(moments.z)});
    if (2.0 * largest > (double(moments.x) + double(moments.y) + double(moments.z)) + 1e-6 * largest)
        throw std::invalid_argument("principal inertia moments must satisfy the physical triangle inequality");
    if (!IsFiniteRotation(rotation))
        throw std::invalid_argument("principal inertia rotation must be a finite nonzero quaternion");
    return {center, moments, glm::quat(glm::normalize(glm::dquat(rotation)))};
}

static std::optional<RigidbodyMassProperties> ReadMassProperties(const nlohmann::json &document)
{
    const auto entry = document.find("mass_properties");
    if (entry == document.end())
        return std::nullopt; // Absence means geometry-derived COM and inertia.
    using namespace component_document_validation;
    if (!entry->is_object() || entry->size() != 3)
        throw std::invalid_argument("mass_properties requires center, moments and rotation");
    RequireFiniteVector(*entry, "center", 3, "Rigidbody.mass_properties");
    RequireFiniteVector(*entry, "moments", 3, "Rigidbody.mass_properties");
    RequireFiniteVector(*entry, "rotation", 4, "Rigidbody.mass_properties");
    const auto &c = entry->at("center"), &i = entry->at("moments"), &q = entry->at("rotation");
    return ValidateMassProperties({c[0].get<float>(), c[1].get<float>(), c[2].get<float>()},
                                  {i[0].get<float>(), i[1].get<float>(), i[2].get<float>()},
                                  {q[3].get<float>(), q[0].get<float>(), q[1].get<float>(), q[2].get<float>()});
}

static void ValidateForceMode(ForceMode mode)
{
    switch (mode) {
    case ForceMode::Force:
    case ForceMode::Acceleration:
    case ForceMode::Impulse:
    case ForceMode::VelocityChange:
        return;
    }
    throw std::invalid_argument("unsupported force mode");
}

SemanticTypeDescriptor DescribeRigidbody()
{
    SemanticTypeDescriptor type;
    type.typeGuid = "native:infernux.Rigidbody";
    type.readableId = "infernux.component.rigidbody";
    type.owner = "engine:native";
    type.origin = "native";
    type.displayName = "Rigidbody";
    type.runtimeProfiles = {"editor", "player", "headless"};
    const auto add = [&](const char *name, const char *kind, nlohmann::json initial) -> nlohmann::json & {
        type.fields.push_back({std::string("Rigidbody.") + name,
                               std::string("FieldType.") + kind,
                               false,
                               {{"field_id", name},
                                {"serialized_name", name},
                                {"serialized", true},
                                {"hidden", false},
                                {"nullable", false},
                                {"storage_kind", "native_property"},
                                {"display_name_key", std::string("rigidbody.") + name},
                                {"tooltip", std::string("rigidbody.tooltip.") + name},
                                {"default", std::move(initial)}}});
        return type.fields.back().attributes;
    };
    const auto enumeration = [&](const char *name, const char *enumName, std::initializer_list<const char *> names,
                                 std::initializer_list<const char *> labels) {
        nlohmann::json members = nlohmann::json::array();
        size_t value = 0;
        for (const char *member : names)
            members.push_back({{"name", member}, {"value", value++}});
        auto &attributes = add(name, "ENUM", {{"$type", "enum"}, {"enum_type", enumName}, {"name", *names.begin()}});
        attributes["enum"] = {{"type_id", std::string("native:infernux.") + enumName},
                              {"members", std::move(members)},
                              {"labels", labels}};
    };

    add("mass", "FLOAT", 1.0)["range"] = {0.001, 1000.0};
    add("drag", "FLOAT", 0.0)["range"] = {0.0, 100.0};
    add("angular_drag", "FLOAT", 0.05)["range"] = {0.0, 100.0};
    add("use_gravity", "BOOL", true);
    add("is_kinematic", "BOOL", false);
    add("constraints", "INT", 0)["flags_type"] = "native:infernux.RigidbodyConstraints";
    enumeration(
        "collision_detection_mode", "CollisionDetectionMode", {"Discrete", "Continuous", "ContinuousDynamic"},
        {"rigidbody.collision.discrete", "rigidbody.collision.continuous", "rigidbody.collision.continuous_dynamic"});
    enumeration("interpolation", "RigidbodyInterpolation", {"None", "Interpolate"},
                {"rigidbody.interpolation.none", "rigidbody.interpolation.interpolate"});
    add("max_angular_velocity", "FLOAT", 50.0)["range"] = {0.0, 1000.0};
    add("max_linear_velocity", "FLOAT", 500.0)["range"] = {0.0, 10000.0};
    return type;
}

} // namespace

namespace
{
const bool registeredRigidbody = ComponentFactory::Register(
    "Rigidbody", [] { return std::make_unique<Rigidbody>(); }, Rigidbody::ValidateSerializedDocument,
    Rigidbody::GetTypeConstraints(), DescribeRigidbody);
} // namespace

// ============================================================================
// Shared helpers
// ============================================================================

template <typename Fn> void Rigidbody::ForEachBody(Fn &&fn)
{
    GameObject *go = nullptr;
    auto *pw = GetActivePhysicsWorld(go);
    if (!pw)
        return;
    const uint32_t bodyId = GetBodyId();
    if (bodyId != 0xFFFFFFFF)
        fn(*pw, bodyId);
}

void Rigidbody::TeleportBodies(PhysicsWorld &pw, GameObject *go, const glm::vec3 &pos, const glm::quat &rot,
                               bool publishTransform)
{
    auto &d = DataMut();
    auto *transform = go->GetTransform();
    auto &tfStore = transform->Store();
    if (publishTransform) {
        {
            TransformECSStore::PhysicsPoseReadScope authoring(tfStore);
            transform->ApplyWorldPoseFromPhysics(pos, rot, true);
            d.lastAuthoredPoseRevision = tfStore.GetAuthoredPoseRevision(transform->GetECSHandle());
            CacheActorPose(pos, rot);
            d.lastSyncedPosition = pos;
            d.lastSyncedRotation = rot;
            d.hasSyncedOnce = true;
        }
        if (!tfStore.IsFrameCacheActive())
            SceneManager::Instance().PublishPhysicsTransformsToRenderer();
    } else if (!d.hasSyncedOnce) {
        TransformECSStore::PhysicsPoseReadScope authoring(tfStore);
        d.lastSyncedPosition = transform->GetPosition();
        d.lastSyncedRotation = transform->GetWorldRotation();
        d.lastAuthoredPoseRevision = tfStore.GetAuthoredPoseRevision(transform->GetECSHandle());
        d.hasSyncedOnce = true;
    }
    const uint32_t bodyId = GetBodyId();
    if (bodyId != 0xFFFFFFFF) {
        pw.SetBodyPosition(bodyId, pos, rot, publishTransform);
    }
    d.previousPhysicsPosition = pos;
    d.previousPhysicsRotation = rot;
    d.currentPhysicsPosition = pos;
    d.currentPhysicsRotation = rot;
    d.hasPhysicsPose = true;
    d.wasSleeping = false;
}

// ============================================================================
// Constructor / Destructor
// ============================================================================

Rigidbody::Rigidbody() : m_store(&PhysicsECSStore::Instance())
{
    m_ecsHandle = m_store->AllocateRigidbody(this);
}

Rigidbody::~Rigidbody()
{
    m_store->ReleaseRigidbody(m_ecsHandle);
}

void Rigidbody::MigrateToStore(PhysicsECSStore &targetStore)
{
    if (m_store == &targetStore)
        return;
    RigidbodyECSData copied = Data();
    copied.actorHandle = {};
    copied.physicsTargetSources = {};
    m_store->ReleaseRigidbody(m_ecsHandle);
    m_store = &targetStore;
    m_ecsHandle = m_store->AllocateRigidbody(this);
    copied.owner = this;
    DataMut() = copied;
}

uint32_t Rigidbody::GetBodyId() const
{
    auto &store = *m_store;
    const auto handle = Data().actorHandle;
    if (!store.IsValid(handle))
        return UINT32_MAX;
    const auto id = store.GetActor(handle).bodyId;
    const auto *binding = PhysicsWorld::Instance().FindBodyRegistration(id);
    return binding && binding->rigidbody == GetECSHandle() ? id : UINT32_MAX;
}

uint32_t Rigidbody::GetParticipatingBodyId() const
{
    auto &store = *m_store;
    const auto handle = Data().actorHandle;
    return store.IsValid(handle) && store.GetActor(handle).bodyInBroadphase ? GetBodyId() : UINT32_MAX;
}

std::optional<std::tuple<uint32_t, uint32_t, uint64_t, uint64_t>> Rigidbody::GetResultTargetEpoch() const
{
    const auto &store = *m_store;
    const auto handle = Data().actorHandle;
    if (!IsEnabled() || !GetGameObject() || !GetGameObject()->IsActiveInHierarchy() || !store.IsValid(handle))
        return std::nullopt;
    // A Jolt body is created at most once for an actor. The actor handle is
    // already assigned when Start or FixedUpdate first registers a result.
    return std::tuple{handle.index, handle.generation, store.GetActor(handle).shapeRevision, GetPhysicsResultEpoch()};
}

void Rigidbody::Awake()
{
    m_store->AttachRigidbody(this);
}

void Rigidbody::OnHierarchyPublished()
{
    m_store->AttachRigidbody(this);
}

void Rigidbody::OnEnable()
{
    auto &store = *m_store;
    if (!store.IsValid(Data().actorHandle))
        store.AttachRigidbody(this);
    NotifyCollidersBodyTypeChanged();
}

void Rigidbody::OnDisable()
{
    PhysicsBody::OnDisable();
    auto &store = *m_store;
    const auto handle = Data().actorHandle;
    if (!store.IsValid(handle))
        return;
    const auto bodyId = GetBodyId();
    if (bodyId != 0xFFFFFFFF)
        PhysicsWorld::Instance().DestroyConstraintsForBody(bodyId);
    if (!IsBeingDestroyed())
        store.RefreshActor(handle);
}

void Rigidbody::OnDestroy()
{
    m_store->DetachRigidbody(this);
}

// ============================================================================
// Property setters
// ============================================================================

std::optional<RigidbodyMassProperties> Rigidbody::PrepareMass(float mass) const
{
    if (!std::isfinite(mass) || mass < 0.001f)
        throw std::invalid_argument("mass must be finite and at least 0.001");
    const auto &d = Data();
    auto properties = m_massProperties;
    if (properties) {
        const glm::vec3 moments = glm::vec3(glm::dvec3(properties->moments) * (double(mass) / d.mass));
        if (!IsFinite(moments) || glm::any(glm::lessThanEqual(moments, glm::vec3(0.0f))))
            throw std::invalid_argument("mass change produces unrepresentable inertia");
        properties->moments = moments;
    }
    PhysicsWorld::Instance().ValidateBodyMassProperties(*this, mass, properties ? &*properties : nullptr);
    return properties;
}

void Rigidbody::ValidateMass(float mass) const
{
    (void)PrepareMass(mass);
}

void Rigidbody::SetMass(float mass)
{
    const auto properties = PrepareMass(mass);
    auto &d = DataMut();
    const bool unchanged = d.mass == mass && !m_massProperties && !properties;
    d.mass = mass;
    m_massProperties = properties;
    if (!unchanged)
        ApplyConstraints();
}

void Rigidbody::SetMassProperties(float mass, const glm::vec3 &center, const glm::vec3 &moments,
                                  const glm::quat &rotation)
{
    if (!std::isfinite(mass) || mass < 0.001f)
        throw std::invalid_argument("mass must be finite and at least 0.001");
    const auto properties = ValidateMassProperties(center, moments, rotation);
    PhysicsWorld::Instance().ValidateBodyMassProperties(*this, mass, &properties);
    auto &data = DataMut();
    data.mass = mass;
    m_massProperties = properties;
    auto &store = *m_store;
    if (store.IsValid(Data().actorHandle))
        store.RefreshActor(Data().actorHandle);
}

void Rigidbody::ResetMassProperties()
{
    PhysicsWorld::Instance().ValidateBodyMassProperties(*this, Data().mass, nullptr);
    m_massProperties.reset();
    auto &store = *m_store;
    if (store.IsValid(Data().actorHandle))
        store.RefreshActor(Data().actorHandle);
}

void Rigidbody::SetDrag(float drag)
{
    if (!std::isfinite(drag) || drag < 0.0f)
        throw std::invalid_argument("drag must be finite and non-negative");
    auto &d = DataMut();
    if (d.drag == drag)
        return;
    d.drag = drag;
    ApplyDragSettings();
}

void Rigidbody::SetAngularDrag(float drag)
{
    if (!std::isfinite(drag) || drag < 0.0f)
        throw std::invalid_argument("angular drag must be finite and non-negative");
    auto &d = DataMut();
    if (d.angularDrag == drag)
        return;
    d.angularDrag = drag;
    ApplyDragSettings();
}

void Rigidbody::SetUseGravity(bool use)
{
    auto &d = DataMut();
    if (d.useGravity == use)
        return;
    d.useGravity = use;
    float factor = d.useGravity ? 1.0f : 0.0f;
    ForEachBody([&](PhysicsWorld &pw, uint32_t id) { pw.SetBodyGravityFactor(id, factor); });
}

void Rigidbody::SetIsKinematic(bool kinematic)
{
    auto &d = DataMut();
    if (d.isKinematic == kinematic)
        return;
    if (!kinematic && m_massProperties)
        PhysicsWorld::Instance().ValidateBodyMassProperties(*this, d.mass, &*m_massProperties);
    d.isKinematic = kinematic;
    NotifyCollidersBodyTypeChanged();
    m_store->NotifyCollisionSceneChanged();

    // The ordered device boundary preserves the actual pose and carries any
    // protected author channels. Invalidate old CPU presentation history;
    // configuration must not drain that boundary or acknowledge newer authors.
    DataMut().hasPhysicsPose = false;
    DataMut().wasSleeping = false;
}

void Rigidbody::SetConstraints(int constraints)
{
    constexpr int kValidConstraintBits = static_cast<int>(RigidbodyConstraints::FreezeAll);
    if (constraints < 0 || (constraints & ~kValidConstraintBits) != 0)
        throw std::invalid_argument("constraints contains unsupported bits");
    auto &d = DataMut();
    if (d.constraints == constraints)
        return;
    PhysicsWorld::Instance().ValidateBodyMassProperties(*this, d.mass, m_massProperties ? &*m_massProperties : nullptr);
    d.constraints = constraints;
    ApplyConstraints();
}

void Rigidbody::SetFreezeRotation(bool freeze)
{
    int rotBits = static_cast<int>(RigidbodyConstraints::FreezeRotation);
    int newConstraints = freeze ? (Data().constraints | rotBits) : (Data().constraints & ~rotBits);
    SetConstraints(newConstraints);
}

void Rigidbody::SetCollisionDetectionMode(int mode)
{
    if (mode < static_cast<int>(CollisionDetectionMode::Discrete) ||
        mode > static_cast<int>(CollisionDetectionMode::ContinuousDynamic)) {
        throw std::invalid_argument("collision detection mode must be Discrete, Continuous, or ContinuousDynamic");
    }
    auto &d = DataMut();
    if (d.collisionDetectionMode == mode)
        return;
    d.collisionDetectionMode = mode;
    ForEachBody([mode](PhysicsWorld &world, uint32_t id) { world.SetBodyCollisionDetectionMode(id, mode); });
}

void Rigidbody::SetInterpolation(int mode)
{
    if (mode < static_cast<int>(RigidbodyInterpolation::None) ||
        mode > static_cast<int>(RigidbodyInterpolation::Interpolate))
        throw std::invalid_argument("interpolation must be None or Interpolate");
    auto &d = DataMut();
    if (d.interpolation == mode)
        return;
    d.interpolation = mode;
    ForEachBody([](PhysicsWorld &world, uint32_t id) { world.InvalidateBodyInterpolation(id); });
}

void Rigidbody::SetMaxAngularVelocity(float vel)
{
    if (!std::isfinite(vel) || vel < 0.0f)
        throw std::invalid_argument("max angular velocity must be finite and non-negative");
    auto &d = DataMut();
    if (d.maxAngularVelocity == vel)
        return;
    d.maxAngularVelocity = vel;
    ForEachBody([vel](PhysicsWorld &pw, uint32_t id) { pw.SetBodyMaxAngularVelocity(id, vel); });
}

void Rigidbody::SetMaxLinearVelocity(float vel)
{
    if (!std::isfinite(vel) || vel < 0.0f)
        throw std::invalid_argument("max linear velocity must be finite and non-negative");
    auto &d = DataMut();
    if (d.maxLinearVelocity == vel)
        return;
    d.maxLinearVelocity = vel;
    ForEachBody([vel](PhysicsWorld &pw, uint32_t id) { pw.SetBodyMaxLinearVelocity(id, vel); });
}

// ============================================================================
// Velocity
// ============================================================================

glm::vec3 Rigidbody::GetPendingVelocity(BodyCommandKind kind, const glm::vec3 &initial) const
{
    for (auto it = m_pendingBodyCommands.rbegin(); it != m_pendingBodyCommands.rend(); ++it)
        if (it->kind == kind)
            return it->value;
    return initial;
}

glm::vec3 Rigidbody::GetVelocity() const
{
    const auto id = GetBodyId();
    return id != UINT32_MAX ? PhysicsWorld::Instance().GetBodyLinearVelocity(id)
                            : GetPendingVelocity(BodyCommandKind::SetLinearVelocity, Data().linearVelocity);
}

void Rigidbody::SetVelocity(const glm::vec3 &vel)
{
    ValidateArticulationCartesianCommand(*this);
    if (!IsFinite(vel))
        throw std::invalid_argument("velocity must contain finite values");
    if (GetBodyId() != UINT32_MAX || !m_pendingBodyCommands.empty()) {
        SubmitBodyCommand({BodyCommandKind::SetLinearVelocity, vel});
    } else {
        auto &data = DataMut();
        data.linearVelocity = vel;
        data.hasLinearVelocity = true;
    }
    m_store->NotifyCollisionSceneChanged();
}

glm::vec3 Rigidbody::GetAngularVelocity() const
{
    const auto id = GetBodyId();
    return id != UINT32_MAX ? PhysicsWorld::Instance().GetBodyAngularVelocity(id)
                            : GetPendingVelocity(BodyCommandKind::SetAngularVelocity, Data().angularVelocity);
}

void Rigidbody::SetAngularVelocity(const glm::vec3 &vel)
{
    ValidateArticulationCartesianCommand(*this);
    if (!IsFinite(vel))
        throw std::invalid_argument("angular velocity must contain finite values");
    if (GetBodyId() != UINT32_MAX || !m_pendingBodyCommands.empty()) {
        SubmitBodyCommand({BodyCommandKind::SetAngularVelocity, vel});
    } else {
        auto &data = DataMut();
        data.angularVelocity = vel;
        data.hasAngularVelocity = true;
    }
    m_store->NotifyCollisionSceneChanged();
}

// ============================================================================
// Forces
// ============================================================================

void Rigidbody::AddForce(const glm::vec3 &force, ForceMode mode)
{
    if (!IsFinite(force))
        throw std::invalid_argument("force must contain finite values");
    ValidateForceMode(mode);
    SubmitBodyCommand({BodyCommandKind::Force, force, glm::vec3(0.0f), mode});
}

void Rigidbody::AddTorque(const glm::vec3 &torque, ForceMode mode)
{
    if (!IsFinite(torque))
        throw std::invalid_argument("torque must contain finite values");
    ValidateForceMode(mode);
    SubmitBodyCommand({BodyCommandKind::Torque, torque, glm::vec3(0.0f), mode});
}

// ============================================================================
// AddForceAtPosition
// ============================================================================

void Rigidbody::AddForceAtPosition(const glm::vec3 &force, const glm::vec3 &position, ForceMode mode)
{
    if (!IsFinite(force) || !IsFinite(position))
        throw std::invalid_argument("force and position must contain finite values");
    ValidateForceMode(mode);
    SubmitBodyCommand({BodyCommandKind::ForceAtPosition, force, position, mode});
}

void Rigidbody::SubmitBodyCommand(BodyCommand command)
{
    ValidateArticulationCartesianCommand(*this);
    if (command.RequiresResidency() && command.value == glm::vec3(0.0f))
        return;
    const uint32_t bodyId = command.RequiresResidency() ? GetParticipatingBodyId() : GetBodyId();
    bool canApplyNow = bodyId != UINT32_MAX;
    if (canApplyNow && command.RequiresResidency()) {
        const auto &store = *m_store;
        const auto handle = Data().actorHandle;
        const auto *actorWorld = store.IsValid(handle) ? store.GetActor(handle).runtimeWorld : nullptr;
        canApplyNow = !actorWorld || !store.HasPendingBroadphaseAdd(*actorWorld, bodyId);
    }
    auto &world = PhysicsWorld::Instance();
    if (canApplyNow && world.CanQueueRigidbodyCommand(bodyId, *this)) {
        FlushPendingBodyCommands();
        if (m_pendingBodyCommands.empty()) {
            ApplyBodyCommand(world, bodyId, command);
            return;
        }
    }
    m_pendingBodyCommands.push_back(std::move(command));
}

void Rigidbody::ApplyBodyCommand(PhysicsWorld &world, uint32_t bodyId, const BodyCommand &command)
{
    if (command.kind == BodyCommandKind::SetLinearVelocity)
        world.SetBodyLinearVelocity(bodyId, command.value);
    else if (command.kind == BodyCommandKind::SetAngularVelocity)
        world.SetBodyAngularVelocity(bodyId, command.value);
    else
        world.QueueBodyForce(bodyId, static_cast<int>(command.kind), static_cast<int>(command.mode), command.value,
                             command.position);
}

void Rigidbody::FlushPendingBodyCommands()
{
    if (m_pendingBodyCommands.empty())
        return;
    const uint32_t bodyId = GetBodyId();
    if (bodyId == UINT32_MAX)
        return;
    auto &world = PhysicsWorld::Instance();
    if (!world.CanQueueRigidbodyCommand(bodyId, *this))
        return;

    const auto &store = *m_store;
    const auto handle = Data().actorHandle;
    const auto *actorWorld = store.IsValid(handle) ? store.GetActor(handle).runtimeWorld : nullptr;
    const bool resident =
        GetParticipatingBodyId() == bodyId && (!actorWorld || !store.HasPendingBroadphaseAdd(*actorWorld, bodyId));
    auto next = m_pendingBodyCommands.begin();
    try {
        for (; next != m_pendingBodyCommands.end() && (resident || !next->RequiresResidency()); ++next)
            ApplyBodyCommand(world, bodyId, *next);
    } catch (...) {
        m_pendingBodyCommands.erase(m_pendingBodyCommands.begin(), next);
        throw;
    }
    m_pendingBodyCommands.erase(m_pendingBodyCommands.begin(), next);
}

// ============================================================================
// Kinematic movement
// ============================================================================

void Rigidbody::MovePosition(const glm::vec3 &position)
{
    if (!IsFinite(position))
        throw std::invalid_argument("position must contain finite values");
    if (!Data().isKinematic)
        throw std::logic_error("MovePosition requires a kinematic Rigidbody");

    GameObject *go = nullptr;
    auto *pw = GetActivePhysicsWorld(go);
    if (!pw)
        throw std::logic_error("MovePosition requires an active physics world");

    // Use current fixed timestep from SceneManager.
    float dt = SceneManager::Instance().GetFixedTimeStep();

    const uint32_t bodyId = GetBodyId();
    if (bodyId == 0xFFFFFFFF)
        throw std::logic_error("MovePosition requires a resident Rigidbody");

    pw->MoveBodyKinematicPosition(bodyId, position, dt);
}

void Rigidbody::MoveRotation(const glm::quat &rotation)
{
    if (!IsFiniteRotation(rotation))
        throw std::invalid_argument("rotation must be a finite non-zero quaternion");
    if (!Data().isKinematic)
        throw std::logic_error("MoveRotation requires a kinematic Rigidbody");

    GameObject *go = nullptr;
    auto *pw = GetActivePhysicsWorld(go);
    if (!pw)
        throw std::logic_error("MoveRotation requires an active physics world");

    float dt = SceneManager::Instance().GetFixedTimeStep();
    const uint32_t bodyId = GetBodyId();
    if (bodyId == 0xFFFFFFFF)
        throw std::logic_error("MoveRotation requires a resident Rigidbody");

    pw->MoveBodyKinematicRotation(bodyId, glm::normalize(rotation), dt);
}

// ============================================================================
// Read-only world info
// ============================================================================

glm::vec3 Rigidbody::GetInertiaTensor() const
{
    return PhysicsWorld::Instance().GetBodyPrincipalInertia(GetBodyId());
}

glm::quat Rigidbody::GetInertiaTensorRotation() const
{
    return PhysicsWorld::Instance().GetBodyPrincipalInertiaRotation(GetBodyId());
}

glm::vec3 Rigidbody::GetWorldCenterOfMass() const
{
    uint32_t bid = GetBodyId();
    return (bid != 0xFFFFFFFF) ? PhysicsWorld::Instance().GetBodyCenterOfMassPosition(bid) : glm::vec3(0.0f);
}

PhysicsBodyMotionState Rigidbody::GetMotionState() const
{
    return GetMotionState(PhysicsStateFields::All);
}

PhysicsBodyMotionState Rigidbody::GetMotionState(PhysicsStateFields fields) const
{
    const uint32_t bodyId = GetBodyId();
    // Numerical fields and identity metadata belong to the same accepted
    // publication, including when later authoring has changed the live actor.
    return PhysicsWorld::Instance().GetBodyMotionState(bodyId, fields);
}

void Rigidbody::ResetMotionStates(const std::vector<Rigidbody *> &bodies, std::vector<PhysicsBodyMotionState> states)
{
    if (bodies.size() != states.size())
        throw std::invalid_argument("reset requires one motion state per Rigidbody");
    if (bodies.empty())
        return;
    auto &world = PhysicsWorld::Instance();
    world.RequireResetPhase(); // Before accessing any scene/component state.
    for (size_t i = 0; i < bodies.size(); ++i) {
        const auto *body = bodies[i];
        const auto &state = states[i];
        if (!body || !body->IsEnabled() || body->IsDestroyed() || !body->GetGameObject())
            throw std::invalid_argument("reset requires live enabled Rigidbodies");
        if (!IsFinite(state.position) || !IsFiniteRotation(state.rotation) || !IsFinite(state.linearVelocity) ||
            !IsFinite(state.angularVelocity))
            throw std::invalid_argument("reset requires finite poses/velocities and nonzero rotations");
    }
    const auto accepted = world.GatherRigidbodyStates(bodies, PhysicsStateFields::None, false, true);
    if (accepted.states.size() != states.size())
        throw std::logic_error("reset metadata batch does not match its requested body count");
    std::unordered_set<uint32_t> identities;
    for (size_t i = 0; i < states.size(); ++i) {
        auto &state = states[i];
        state.bodyId = accepted.states[i].bodyId;
        if (!identities.insert(state.bodyId).second)
            throw std::invalid_argument("reset cannot contain duplicate bodies");
        state.rotation = glm::quat(glm::normalize(glm::dquat(state.rotation)));
    }
    world.ResetBodyMotionStates(states);
    // Initialize all physical caches before publishing any parent Transform.
    for (size_t i = 0; i < bodies.size(); ++i) {
        auto &data = bodies[i]->DataMut();
        const auto &state = states[i];
        bodies[i]->InvalidatePhysicsResults();
        bodies[i]->m_pendingBodyCommands.clear();
        data.linearVelocity = state.linearVelocity;
        data.angularVelocity = state.angularVelocity;
        data.hasLinearVelocity = data.hasAngularVelocity = false;
        data.previousPhysicsPosition = data.currentPhysicsPosition = state.position;
        data.previousPhysicsRotation = data.currentPhysicsRotation = state.rotation;
        data.hasPhysicsPose = true;
        data.wasSleeping = false;
    }
    std::vector<std::pair<size_t, size_t>> publicationOrder;
    publicationOrder.reserve(bodies.size());
    for (size_t i = 0; i < bodies.size(); ++i) {
        size_t depth = 0;
        for (auto *parent = bodies[i]->GetGameObject()->GetParent(); parent; parent = parent->GetParent())
            ++depth;
        publicationOrder.emplace_back(depth, i);
    }
    std::sort(publicationOrder.begin(), publicationOrder.end());
    for (const auto &[depth, i] : publicationOrder) {
        auto *body = bodies[i];
        const auto &state = states[i];
        auto *go = body->GetGameObject();
        auto *transform = go->GetTransform();
        TransformECSStore::PhysicsPoseReadScope applying(transform->Store());
        transform->ApplyWorldPoseFromPhysics(state.position, state.rotation, true);
        auto &data = body->DataMut();
        data.lastSyncedPosition = state.position;
        data.lastSyncedRotation = transform->GetWorldRotation();
        data.hasSyncedOnce = true;
        body->CacheActorPose(data.lastSyncedPosition, data.lastSyncedRotation);
    }
    if (!bodies.empty())
        SceneManager::Instance().PublishPhysicsTransformsToRenderer();
}

glm::vec3 Rigidbody::GetPosition() const
{
    auto *go = GetGameObject();
    if (!go)
        return glm::vec3(0.0f);

    uint32_t bid = GetBodyId();
    if (bid == 0xFFFFFFFF) {
        if (auto *tf = go->GetTransform())
            return tf->GetPosition();
        return glm::vec3(0.0f);
    }

    return PhysicsWorld::Instance().GetBodyPosition(bid);
}

void Rigidbody::SetPosition(const glm::vec3 &position)
{
    ValidateArticulationCartesianCommand(*this, true);
    if (!IsFinite(position))
        throw std::invalid_argument("position must contain finite values");
    auto *go = GetGameObject();
    if (!go)
        throw std::runtime_error("cannot set position on a detached Rigidbody");
    auto *transform = go->GetTransform();
    if (!transform)
        throw std::logic_error("Rigidbody owner has no Transform");

    auto &world = PhysicsWorld::Instance();
    const uint32_t bodyId = GetBodyId();
    const bool hasBody = world.IsInitialized() && bodyId != 0xFFFFFFFF;
    if (hasBody) {
        world.SetBodyPositionOnly(bodyId, position);
        if (const auto *entry = world.FindBodyRegistration(bodyId);
            entry && entry->backend == PhysicsWorld::Backend::Cpu)
            SceneManager::Instance().NotifyAuthorPresentationChanged(go);
    }
    if (!hasBody || !SceneManager::Instance().IsPlaying()) {
        transform->SetPosition(position);
        auto &d = DataMut();
        d.lastSyncedPosition = position;
        d.lastAuthoredPoseRevision[0] = transform->Store().GetAuthoredPoseRevision(transform->GetECSHandle())[0];
        auto &store = *m_store;
        if (store.IsValid(d.actorHandle))
            store.GetActor(d.actorHandle).lastSyncedPos = position;
    }
    DataMut().hasPhysicsPose = false;
    DataMut().wasSleeping = false;
}

glm::quat Rigidbody::GetRotation() const
{
    auto *go = GetGameObject();
    if (!go)
        return glm::quat(1.0f, 0.0f, 0.0f, 0.0f);

    uint32_t bid = GetBodyId();
    if (bid == 0xFFFFFFFF) {
        if (auto *tf = go->GetTransform())
            return tf->GetWorldRotation();
        return glm::quat(1.0f, 0.0f, 0.0f, 0.0f);
    }

    return PhysicsWorld::Instance().GetBodyRotation(bid);
}

void Rigidbody::SetRotation(const glm::quat &rotation)
{
    ValidateArticulationCartesianCommand(*this, true);
    if (!IsFiniteRotation(rotation))
        throw std::invalid_argument("rotation must be a finite non-zero quaternion");
    auto *go = GetGameObject();
    if (!go)
        throw std::runtime_error("cannot set rotation on a detached Rigidbody");
    auto *transform = go->GetTransform();
    if (!transform)
        throw std::logic_error("Rigidbody owner has no Transform");

    const glm::quat normalized = glm::normalize(rotation);
    auto &world = PhysicsWorld::Instance();
    const uint32_t bodyId = GetBodyId();
    const bool hasBody = world.IsInitialized() && bodyId != 0xFFFFFFFF;
    if (hasBody) {
        world.SetBodyRotationOnly(bodyId, normalized);
        if (const auto *entry = world.FindBodyRegistration(bodyId);
            entry && entry->backend == PhysicsWorld::Backend::Cpu)
            SceneManager::Instance().NotifyAuthorPresentationChanged(go);
    }
    if (!hasBody || !SceneManager::Instance().IsPlaying()) {
        transform->SetWorldRotation(normalized);
        auto &d = DataMut();
        d.lastSyncedRotation = normalized;
        d.lastAuthoredPoseRevision[1] = transform->Store().GetAuthoredPoseRevision(transform->GetECSHandle())[1];
        auto &store = *m_store;
        if (store.IsValid(d.actorHandle))
            store.GetActor(d.actorHandle).lastSyncedRot = normalized;
    }
    DataMut().hasPhysicsPose = false;
    DataMut().wasSleeping = false;
}

// ============================================================================
// Sleep
// ============================================================================

bool Rigidbody::IsSleeping() const
{
    uint32_t bid = GetBodyId();
    return (bid != 0xFFFFFFFF) ? PhysicsWorld::Instance().IsBodySleeping(bid) : true;
}

void Rigidbody::WakeUp()
{
    ValidateArticulationCartesianCommand(*this);
    auto *go = GetGameObject();
    if (!go)
        return;

    auto &pw = PhysicsWorld::Instance();
    const uint32_t bodyId = GetBodyId();
    if (bodyId != 0xFFFFFFFF) {
        pw.ActivateBody(bodyId);
        if (const auto *entry = pw.FindBodyRegistration(bodyId); entry && entry->backend == PhysicsWorld::Backend::Cpu)
            SceneManager::Instance().NotifyAuthorPresentationChanged(go);
    }
}

void Rigidbody::Sleep()
{
    ValidateArticulationCartesianCommand(*this);
    auto *go = GetGameObject();
    if (!go)
        return;

    auto &pw = PhysicsWorld::Instance();
    const uint32_t bodyId = GetBodyId();
    if (bodyId != 0xFFFFFFFF) {
        pw.DeactivateBody(bodyId);
        if (const auto *entry = pw.FindBodyRegistration(bodyId); entry && entry->backend == PhysicsWorld::Backend::Cpu)
            SceneManager::Instance().NotifyAuthorPresentationChanged(go);
    }
}

// ============================================================================
// Physics → Transform writeback (called after Jolt step)
// ============================================================================

bool Rigidbody::SyncPhysicsToTransform(const PhysicsBodyMotionState &state, bool sleeping, bool snap)
{
    auto &d = DataMut();
    auto *go = GetGameObject();
    if (!go)
        return false;

    const auto bodyPos = state.position;
    const auto bodyRot = state.rotation;
    // Sleep does not prevent an explicit pose command between Fixed steps.
    if (sleeping && d.wasSleeping && d.hasPhysicsPose && bodyPos == d.currentPhysicsPosition &&
        !RotationChanged(bodyRot, d.currentPhysicsRotation))
        return false;
    d.wasSleeping = sleeping;

    Transform *tf = go->GetTransform();
    if (!tf)
        return false;

    TransformECSStore::PhysicsPoseReadScope applying(tf->Store());

    const bool firstPose = !d.hasPhysicsPose;
    if (firstPose || sleeping || snap) {
        d.previousPhysicsPosition = bodyPos;
        d.previousPhysicsRotation = bodyRot;
    } else {
        d.previousPhysicsPosition = d.currentPhysicsPosition;
        d.previousPhysicsRotation = d.currentPhysicsRotation;
    }
    d.currentPhysicsPosition = bodyPos;
    d.currentPhysicsRotation = bodyRot;
    d.hasPhysicsPose = true;

    if (d.interpolation == static_cast<int>(RigidbodyInterpolation::None) || firstPose || sleeping || snap)
        return PublishPhysicsPose(bodyPos, bodyRot);
    CacheActorPose(d.lastSyncedPosition, d.lastSyncedRotation);
    return false;
}

bool Rigidbody::RebaseCpuPhysicsPose()
{
    const auto &d = Data();
    return d.hasPhysicsPose && PublishPhysicsPose(d.lastSyncedPosition, d.lastSyncedRotation);
}

namespace
{
PhysicsBodyPoseUpdate InterpolatedPose(const glm::vec3 &previousPosition, const glm::quat &previousRotation,
                                       const glm::vec3 &position, const glm::quat &rotation, float alpha)
{
    const float t = std::clamp(alpha, 0.0f, 1.0f);
    PhysicsBodyPoseUpdate pose;
    pose.position = glm::mix(previousPosition, position, t);
    pose.rotation = glm::normalize(glm::slerp(glm::normalize(previousRotation), glm::normalize(rotation), t));
    return pose;
}
} // namespace

std::optional<PhysicsBodyPoseUpdate> Rigidbody::PreviewCpuPresentationPose(const PhysicsBodyPoseUpdate *update,
                                                                           bool sleeping, bool fixed, bool interpolated,
                                                                           float alpha) const
{
    const auto &d = Data();
    if (update) {
        if (sleeping && d.wasSleeping && d.hasPhysicsPose && update->position == d.currentPhysicsPosition &&
            !RotationChanged(update->rotation, d.currentPhysicsRotation))
            return PhysicsBodyPoseUpdate{update->bodyId, d.lastSyncedPosition, d.lastSyncedRotation};
        if (!fixed || sleeping || !d.hasPhysicsPose ||
            d.interpolation == static_cast<int>(RigidbodyInterpolation::None))
            return *update;
        return InterpolatedPose(d.currentPhysicsPosition, d.currentPhysicsRotation, update->position, update->rotation,
                                alpha);
    }
    if (!d.hasPhysicsPose)
        return std::nullopt;
    if (interpolated) {
        if (d.interpolation == static_cast<int>(RigidbodyInterpolation::None))
            return PhysicsBodyPoseUpdate{UINT32_MAX, d.currentPhysicsPosition, d.currentPhysicsRotation};
        return InterpolatedPose(d.previousPhysicsPosition, d.previousPhysicsRotation, d.currentPhysicsPosition,
                                d.currentPhysicsRotation, alpha);
    }
    return PhysicsBodyPoseUpdate{UINT32_MAX, d.lastSyncedPosition, d.lastSyncedRotation};
}

bool Rigidbody::ApplyInterpolatedTransform(float alpha)
{
    auto &d = DataMut();
    if (!d.hasPhysicsPose)
        return false;

    if (d.interpolation == static_cast<int>(RigidbodyInterpolation::None)) {
        // A normal fixed-step publication has already written this pose. A
        // mode handoff may still need the complete sample, but must not consume
        // a newer authored Transform before its normal physics boundary.
        if (d.currentPhysicsPosition == d.lastSyncedPosition &&
            !RotationChanged(d.currentPhysicsRotation, d.lastSyncedRotation))
            return false;
        return PublishPhysicsPose(d.currentPhysicsPosition, d.currentPhysicsRotation);
    }

    const auto pose = InterpolatedPose(d.previousPhysicsPosition, d.previousPhysicsRotation, d.currentPhysicsPosition,
                                       d.currentPhysicsRotation, alpha);
    return PublishPhysicsPose(pose.position, pose.rotation);
}

void Rigidbody::CacheCpuPhysicsPose(const glm::vec3 &position, const glm::quat &rotation, bool positionApplied,
                                    bool rotationApplied)
{
    auto *go = GetGameObject();
    auto *transform = go ? go->GetTransform() : nullptr;
    if (!transform)
        return;
    auto &data = DataMut();
    const auto revision = transform->Store().GetAuthoredPoseRevision(transform->GetECSHandle());
    if (positionApplied) {
        data.lastSyncedPosition = position;
        data.previousPhysicsPosition = data.currentPhysicsPosition = position;
        data.lastAuthoredPoseRevision[0] = revision[0];
    }
    if (rotationApplied) {
        data.lastSyncedRotation = rotation;
        data.previousPhysicsRotation = data.currentPhysicsRotation = rotation;
        data.lastAuthoredPoseRevision[1] = revision[1];
    }
    if (positionApplied && rotationApplied) {
        data.hasSyncedOnce = true;
        data.hasPhysicsPose = true;
    }
    auto &store = *m_store;
    if (store.IsValid(data.actorHandle)) {
        auto &actor = store.GetActor(data.actorHandle);
        if (positionApplied)
            actor.lastSyncedPos = position;
        if (rotationApplied)
            actor.lastSyncedRot = rotation;
    }
}

bool Rigidbody::HasPendingPhysicsTarget(uint8_t channels) const
{
    const auto &sources = Data().physicsTargetSources;
    for (size_t channel = 0; channel < sources.size(); ++channel) {
        if ((channels & (1u << channel)) == 0)
            continue;
        const auto *author = sources[channel].Get();
        if (!author)
            continue;
        const auto *owner = GetGameObject();
        const auto *transform = owner ? owner->GetTransform() : nullptr;
        if (author->bodyId == GetBodyId() && author->rigidbody.GetComponent() == this &&
            author->ownerTransform.GetComponent() == transform)
            return true;
    }
    return false;
}

void Rigidbody::CompletePhysicsTarget(const PhysicsTargetSource &source, uint8_t channels)
{
    const auto completed = source;
    const auto *author = completed.Get();
    auto *owner = GetGameObject();
    if (!author || !owner || author->bodyId != GetBodyId() || author->rigidbody.GetComponent() != this ||
        author->ownerTransform.GetComponent() != owner->GetTransform())
        return;
    auto &sources = DataMut().physicsTargetSources;
    for (size_t channel = 0; channel < sources.size(); ++channel)
        if ((channels & (1u << channel)) != 0 && sources[channel] == completed)
            sources[channel] = {};
}

uint8_t Rigidbody::WritablePhysicsPoseChannels(bool gpuRead) const
{
    const auto &d = Data();
    const auto *tf = GetGameObject() ? GetGameObject()->GetTransform() : nullptr;
    if (!tf)
        return 0;
    const auto &physics = *m_store;
    const auto authored = tf->Store().GetAuthoredPoseRevision(tf->GetECSHandle());
    if (physics.IsValid(d.actorHandle)) {
        const auto &actor = physics.GetActor(d.actorHandle);
        if ((!gpuRead && actor.centerTransformDirty) ||
            (gpuRead && (actor.centerTransformDirty || actor.shapeTransformDirty) &&
             authored == d.lastAuthoredPoseRevision))
            return 0;
    }
    constexpr auto position = static_cast<uint8_t>(PhysicsTargetChannels::Position);
    constexpr auto rotation = static_cast<uint8_t>(PhysicsTargetChannels::Rotation);
    const bool applyPosition = authored[0] == d.lastAuthoredPoseRevision[0] && !HasPendingPhysicsTarget(position);
    const bool applyRotation = authored[1] == d.lastAuthoredPoseRevision[1] && !HasPendingPhysicsTarget(rotation);
    return (applyPosition ? position : 0) | (applyRotation ? rotation : 0);
}

bool Rigidbody::PublishPhysicsPose(const glm::vec3 &presentedPos, const glm::quat &presentedRot)
{
    const auto channels = WritablePhysicsPoseChannels();
    if (!channels)
        return false;
    const bool applyPosition = channels & static_cast<uint8_t>(PhysicsTargetChannels::Position);
    const bool applyRotation = channels & static_cast<uint8_t>(PhysicsTargetChannels::Rotation);
    auto &d = DataMut();
    auto *tf = GetGameObject()->GetTransform();
    auto &tfStore = tf->Store();
    const bool hasParent = GetGameObject()->GetParent() != nullptr;
    TransformECSStore::PhysicsPoseReadScope applying(tfStore);
    // Unparented rigidbodies whose pose channels were not authored since the
    // last sync already carry their exact world pose in lastSyncedPosition /
    // lastSyncedRotation, avoiding a 3x3 matrix polar/quaternion extraction.
    const bool useCachedPose = d.hasSyncedOnce && !hasParent;
    const auto worldPosition = (useCachedPose && applyPosition) ? d.lastSyncedPosition : tf->GetWorldPosition();
    const auto worldRotation = (useCachedPose && applyRotation) ? d.lastSyncedRotation : tf->GetWorldRotation();
    const bool moved = (applyPosition && presentedPos != worldPosition) ||
                       (applyRotation && RotationChanged(presentedRot, worldRotation));
    if (moved)
        tf->ApplyWorldPoseFromPhysics(applyPosition ? presentedPos : worldPosition,
                                      applyRotation ? presentedRot : worldRotation, applyRotation);
    const auto revision = tfStore.GetAuthoredPoseRevision(tf->GetECSHandle());
    if (applyPosition) {
        d.lastSyncedPosition =
            (!moved || hasParent) ? (useCachedPose && !moved ? worldPosition : tf->GetWorldPosition()) : presentedPos;
        d.lastAuthoredPoseRevision[0] = revision[0];
    }
    if (applyRotation) {
        d.lastSyncedRotation = (!moved || hasParent)
                                   ? (useCachedPose && !moved ? worldRotation : tf->GetWorldRotation())
                                   : glm::normalize(presentedRot);
        d.lastAuthoredPoseRevision[1] = revision[1];
    }
    d.hasSyncedOnce = true;
    CacheActorPose(d.lastSyncedPosition, d.lastSyncedRotation);
    return moved;
}

void Rigidbody::SyncExternalMovesToPhysics(float fixedDeltaTime, uint8_t ancestorPoseChannels)
{
    auto &d = DataMut();
    auto *go = GetGameObject();
    if (!go)
        return;

    Transform *tf = go->GetTransform();
    if (!tf)
        return;

    glm::vec3 currentPos = tf->GetPosition();
    glm::quat currentRot = tf->GetWorldRotation();
    const auto authoredRevision = tf->Store().GetAuthoredPoseRevision(tf->GetECSHandle());

    const float posEps = 1e-4f;

    // Registration captures the authored initial pose before reserving a
    // native body. A missing component cache uses that same author baseline;
    // discovering external writes never requires reading solver state.
    if (!d.hasSyncedOnce) {
        auto &store = *m_store;
        const bool hasActor = store.IsValid(d.actorHandle);
        d.lastSyncedPosition = hasActor ? store.GetActor(d.actorHandle).lastSyncedPos : currentPos;
        d.lastSyncedRotation = hasActor ? store.GetActor(d.actorHandle).lastSyncedRot : currentRot;
        d.hasSyncedOnce = true;
    }

    const bool positionAuthored = authoredRevision[0] != d.lastAuthoredPoseRevision[0];
    const bool rotationAuthored = authoredRevision[1] != d.lastAuthoredPoseRevision[1];
    // An explicit author write can restore an old Transform after the solver
    // has moved away from it. Its revision, rather than stale cache equality,
    // establishes the command that must reach the owning solver.
    // A lazy physics read can refresh a parent's CPU pose without authoring
    // this independent body. Only an authored hierarchy change makes that
    // world-space cache difference a command; collider edits alone do not.
    const bool posDiff = positionAuthored ||
                         ((ancestorPoseChannels & 1u) != 0 && glm::length(currentPos - d.lastSyncedPosition) > posEps);
    const bool rotDiff =
        rotationAuthored || ((ancestorPoseChannels & 2u) != 0 && RotationChanged(currentRot, d.lastSyncedRotation));

    if (!posDiff && !rotDiff) {
        d.lastAuthoredPoseRevision = authoredRevision;
        return;
    }

    auto &pw = PhysicsWorld::Instance();
    if (!pw.IsInitialized())
        return;

    const uint32_t bodyId = GetBodyId();
    if (bodyId == 0xFFFFFFFF)
        return;

    if (d.isKinematic && fixedDeltaTime > 0.0f) {
        // A kinematic Transform animated into a fixed step should carry
        // contact velocity, matching Unity's script-driven kinematic bodies.
        const uint32_t channels = (posDiff ? static_cast<uint32_t>(PhysicsTargetChannels::Position) : 0u) |
                                  (rotDiff ? static_cast<uint32_t>(PhysicsTargetChannels::Rotation) : 0u);
        const auto source = pw.MoveBodyKinematicAuthored(bodyId, currentPos, currentRot, channels, fixedDeltaTime,
                                                         PhysicsWorld::kMaxTransformDriveSpeed, authoredRevision);
        for (size_t channel = 0; channel < d.physicsTargetSources.size(); ++channel)
            if ((channels & (1u << channel)) != 0)
                d.physicsTargetSources[channel] = source;
        d.lastSyncedPosition = currentPos;
        d.lastSyncedRotation = currentRot;
        CacheActorPose(currentPos, currentRot);
    } else if (posDiff && rotDiff) {
        TeleportBodies(pw, go, currentPos, currentRot);
    } else {
        if (posDiff) {
            pw.SetBodyPositionOnly(bodyId, currentPos);
            d.lastSyncedPosition = currentPos;
        }
        if (rotDiff) {
            pw.SetBodyRotationOnly(bodyId, currentRot);
            d.lastSyncedRotation = currentRot;
        }
        d.lastAuthoredPoseRevision = authoredRevision;
        d.hasPhysicsPose = false;
        CacheActorPose(d.lastSyncedPosition, d.lastSyncedRotation);
    }

    d.lastAuthoredPoseRevision = authoredRevision;
    // Update cache
    d.lastSyncedPosition = currentPos;
    d.lastSyncedRotation = currentRot;
}

bool Rigidbody::HasBody() const
{
    auto *go = GetGameObject();
    if (!go)
        return false;

    return GetBodyId() != 0xFFFFFFFF;
}

// ============================================================================
// Internal helpers
// ============================================================================

PhysicsWorld *Rigidbody::GetActivePhysicsWorld(GameObject *&outGo) const
{
    outGo = GetGameObject();
    if (!outGo)
        return nullptr;
    auto &pw = PhysicsWorld::Instance();
    return pw.IsInitialized() ? &pw : nullptr;
}

void Rigidbody::NotifyCollidersBodyTypeChanged()
{
    auto &store = *m_store;
    const auto handle = Data().actorHandle;
    if (!store.IsValid(handle))
        return;
    if (!Data().isKinematic) {
        for (auto *collider : store.GetActor(handle).colliders) {
            auto *mesh = dynamic_cast<MeshCollider *>(collider);
            if (mesh && mesh->IsEnabled() && !mesh->IsConvex())
                mesh->SetConvex(true);
        }
    }
    store.RefreshActor(handle);
}

void Rigidbody::CacheActorPose(const glm::vec3 &position, const glm::quat &rotation)
{
    auto &store = *m_store;
    if (store.IsValid(Data().actorHandle)) {
        auto &actor = store.GetActor(Data().actorHandle);
        actor.lastSyncedPos = position;
        actor.lastSyncedRot = rotation;
    }
}

void Rigidbody::CaptureAuthorPoseCache()
{
    auto *transform = GetGameObject()->GetTransform();
    auto &tfStore = transform->Store();
    TransformECSStore::PhysicsPoseReadScope authoring(tfStore);
    auto &data = DataMut();
    if (!data.hasSyncedOnce) {
        data.lastSyncedPosition = transform->GetPosition();
        data.lastSyncedRotation = transform->GetWorldRotation();
        data.lastAuthoredPoseRevision = tfStore.GetAuthoredPoseRevision(transform->GetECSHandle());
        data.hasSyncedOnce = true;
    }
}

void Rigidbody::ApplyDragSettings()
{
    const auto &d = Data();
    ForEachBody([&](PhysicsWorld &pw, uint32_t id) { pw.SetBodyDamping(id, d.drag, d.angularDrag); });
}

void Rigidbody::ApplyConstraints()
{
    const auto &d = Data();
    // Convert Unity constraints bitmask to Jolt EAllowedDOFs.
    // Unity constraints bits start at bit 1 (FreezePositionX=2), Jolt at bit 0.
    int joltAllowed = 0x3F & ~(d.constraints >> 1);
    ForEachBody([&](PhysicsWorld &pw, uint32_t id) { pw.SetBodyAllowedDOFs(id, joltAllowed, d.mass); });
}

void Rigidbody::ApplyVelocityLimits()
{
    const auto &d = Data();
    ForEachBody([&](PhysicsWorld &pw, uint32_t id) {
        pw.SetBodyMaxAngularVelocity(id, d.maxAngularVelocity);
        pw.SetBodyMaxLinearVelocity(id, d.maxLinearVelocity);
    });
}

// ============================================================================
// Serialization
// ============================================================================

nlohmann::json Rigidbody::SerializeDocument() const
{
    const auto &d = Data();
    auto j = PhysicsBody::SerializeDocument();
    j["mass"] = d.mass;
    if (m_massProperties) {
        const auto &p = *m_massProperties;
        j["mass_properties"] = {{"center", {p.center.x, p.center.y, p.center.z}},
                                {"moments", {p.moments.x, p.moments.y, p.moments.z}},
                                {"rotation", {p.rotation.x, p.rotation.y, p.rotation.z, p.rotation.w}}};
    }
    j["drag"] = d.drag;
    j["angular_drag"] = d.angularDrag;
    j["use_gravity"] = d.useGravity;
    j["is_kinematic"] = d.isKinematic;
    j["constraints"] = d.constraints;
    j["collision_detection_mode"] = d.collisionDetectionMode;
    j["interpolation"] = d.interpolation;
    j["max_angular_velocity"] = d.maxAngularVelocity;
    j["max_linear_velocity"] = d.maxLinearVelocity;
    return j;
}

static void ValidateRigidbodyDocument(const nlohmann::json &j, std::string_view type)
{
    using namespace component_document_validation;
    ValidateComponentDocument(j, type,
                              {"mass", "drag", "angular_drag", "use_gravity", "is_kinematic", "constraints",
                               "collision_detection_mode", "interpolation", "max_angular_velocity",
                               "max_linear_velocity"},
                              {"mass_properties"});
    (void)ReadMassProperties(j);
    const float mass = RequireFiniteFloat(j, "mass", "Rigidbody");
    const float drag = RequireFiniteFloat(j, "drag", "Rigidbody");
    const float angularDrag = RequireFiniteFloat(j, "angular_drag", "Rigidbody");
    RequireBoolean(j, "use_gravity", "Rigidbody");
    RequireBoolean(j, "is_kinematic", "Rigidbody");
    const int constraints = RequireInteger(j, "constraints", "Rigidbody");
    const int collisionDetectionMode = RequireInteger(j, "collision_detection_mode", "Rigidbody");
    const int interpolation = RequireInteger(j, "interpolation", "Rigidbody");
    const float maxAngularVelocity = RequireFiniteFloat(j, "max_angular_velocity", "Rigidbody");
    const float maxLinearVelocity = RequireFiniteFloat(j, "max_linear_velocity", "Rigidbody");

    if (mass < 0.001f)
        throw std::invalid_argument("Rigidbody.mass must be at least 0.001");
    if (drag < 0.0f || angularDrag < 0.0f)
        throw std::invalid_argument("Rigidbody drag values must be non-negative");
    constexpr int kValidConstraintBits = static_cast<int>(RigidbodyConstraints::FreezeAll);
    if (constraints < 0 || (constraints & ~kValidConstraintBits) != 0)
        throw std::invalid_argument("Rigidbody.constraints contains unsupported bits");
    if (collisionDetectionMode < static_cast<int>(CollisionDetectionMode::Discrete) ||
        collisionDetectionMode > static_cast<int>(CollisionDetectionMode::ContinuousDynamic))
        throw std::invalid_argument("Rigidbody.collision_detection_mode is unsupported");
    if (interpolation < static_cast<int>(RigidbodyInterpolation::None) ||
        interpolation > static_cast<int>(RigidbodyInterpolation::Interpolate))
        throw std::invalid_argument("Rigidbody.interpolation is unsupported");
    if (maxAngularVelocity < 0.0f || maxLinearVelocity < 0.0f)
        throw std::invalid_argument("Rigidbody velocity limits must be non-negative");
}

void Rigidbody::ValidateSerializedDocument(const nlohmann::json &j)
{
    ValidateRigidbodyDocument(j, "Rigidbody");
}

bool Rigidbody::DeserializeDocument(const nlohmann::json &j)
{
    try {
        ValidateRigidbodyDocument(j, GetTypeName());

        RigidbodyECSData staged = Data();
        staged.mass = j.at("mass").get<float>();
        const auto properties = ReadMassProperties(j);
        staged.drag = j.at("drag").get<float>();
        staged.angularDrag = j.at("angular_drag").get<float>();
        staged.useGravity = j.at("use_gravity").get<bool>();
        staged.isKinematic = j.at("is_kinematic").get<bool>();
        staged.constraints = j.at("constraints").get<int>();
        staged.collisionDetectionMode = j.at("collision_detection_mode").get<int>();
        staged.interpolation = j.at("interpolation").get<int>();
        staged.maxAngularVelocity = j.at("max_angular_velocity").get<float>();
        staged.maxLinearVelocity = j.at("max_linear_velocity").get<float>();

        PhysicsWorld::Instance().ValidateBodyMassProperties(*this, staged.mass, properties ? &*properties : nullptr);

        if (!PhysicsBody::DeserializeDocument(j))
            return false;
        DataMut() = staged;
        m_massProperties = properties;
        // Propagate all settings to Jolt bodies (e.g. when edited in Inspector during play)
        NotifyCollidersBodyTypeChanged();

        return true;
    } catch (const std::exception &e) {
        INXLOG_ERROR("Rigidbody::Deserialize failed: ", e.what());
        return false;
    }
}

std::unique_ptr<Component> Rigidbody::Clone() const
{
    auto clone = std::make_unique<Rigidbody>();
    CopyRigidbodyAuthoringTo(*clone);
    return clone;
}

void Rigidbody::CopyRigidbodyAuthoringTo(Rigidbody &clone) const
{
    CopyPhysicsBodyAuthoringTo(clone);
    const auto &src = Data();
    auto &dst = clone.DataMut();
    dst.mass = src.mass;
    clone.m_massProperties = m_massProperties;
    dst.drag = src.drag;
    dst.angularDrag = src.angularDrag;
    dst.useGravity = src.useGravity;
    dst.isKinematic = src.isKinematic;
    dst.constraints = src.constraints;
    dst.collisionDetectionMode = src.collisionDetectionMode;
    dst.interpolation = src.interpolation;
    dst.maxAngularVelocity = src.maxAngularVelocity;
    dst.maxLinearVelocity = src.maxLinearVelocity;
}

} // namespace infernux
