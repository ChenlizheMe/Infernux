// SPDX-FileCopyrightText: 2026 Infernux contributors
// SPDX-License-Identifier: Apache-2.0
//
// Internal types, Jolt/GPU conversion helpers, and shared execution structures
// used across the PhysicsWorld translation units.

#pragma once

#include <Jolt/Jolt.h>
#include <Jolt/Core/Factory.h>
#include <Jolt/Physics/Collision/Shape/BoxShape.h>
#include <Jolt/Physics/Collision/Shape/Shape.h>
#include <Jolt/RegisterTypes.h>
#include "../BoxCollider.h"
#include "../Collider.h"
#include "../Component.h"
#include "../GameObject.h"
#include "../MeshCollider.h"
#include "../Ragdoll.h"
#include "../Rigidbody.h"
#include "../RuntimeWorld.h"
#include "../Scene.h"
#include "../SceneManager.h"
#include "../TagLayerManager.h"
#include "../Transform.h"
#include "../TransformECSStore.h"
#include "JoltCpuControl.h"
#include "JoltCpuQueries.h"
#include "PhysicsBodyCommand.h"
#include "PhysicsContactTypes.h"
#include "PhysicsDomain.h"
#include "PhysicsGpuRenderBindings.h"
#include "PhysicsGpuRenderPoses.h"
#include "PhysicsLayers.h"
#include "PhysicsMass.h"
#include "PhysicsShapeAuthoring.h"
#include "PhysicsShapeLeaves.h"
#include "PhysicsWorld.h"
#include "inxphygpu/InxPhyGpuParticleExport.h"
#include "inxphygpu/InxPhyGpuProgramSources.h"
#include "inxphygpu/InxPhyGpuSceneRuntime.h"
#include "inxphygpu/contact_report_layout.slang"
#include <algorithm>
#include <array>
#include <cmath>
#include <core/config/EngineConfig.h>
#include <core/log/InxLog.h>
#include <core/threading/FrameWorkOwner.h>
#include <deque>
#include <exception>
#include <function/renderer/particle/ParticleGpuCollisionScene.h>
#include <function/renderer/rhi/RhiComputeHost.h>
#include <function/renderer/rhi/RhiComputeKernel.h>
#include <function/resources/PhysicMaterial/PhysicMaterial.h>
#include <limits>
#include <map>
#include <stdexcept>
#include <tuple>
#include <type_traits>
#include <unordered_set>
#include <utility>
#include <variant>

namespace infernux
{

namespace physics_world_detail
{
inline JPH::Vec3 CpuVector(const glm::vec4 &v)
{
    return JPH::Vec3(v.x, v.y, v.z);
}
inline JPH::RVec3 CpuPosition(const glm::vec4 &v)
{
    return JPH::RVec3(v.x, v.y, v.z);
}
inline JPH::Quat CpuRotation(const glm::vec4 &q)
{
    return JPH::Quat(q.x, q.y, q.z, q.w);
}
inline bool Finite(const glm::vec3 &v)
{
    return std::isfinite(v.x) && std::isfinite(v.y) && std::isfinite(v.z);
}
inline glm::vec4 Vector(const glm::vec3 &v)
{
    if (!Finite(v))
        throw std::invalid_argument("Physics vector must be finite");
    return {v.x, v.y, v.z, 0};
}
inline glm::vec3 Vector(const glm::vec4 &v)
{
    return {v.x, v.y, v.z};
}

inline bool IsMotionExport(const PhysicsDeviceQueryOutput &binding)
{
    return binding.field <= PhysicsDeviceQueryField::MotionInverseInertia;
}

inline void ValidateStateExportOverlap(const std::vector<PhysicsDeviceQueryOutput> &bindings, size_t bodies,
                                       size_t boxes)
{
    std::vector<uint64_t> sizes;
    sizes.reserve(bindings.size());
    for (const auto &binding : bindings) {
        const auto total = IsMotionExport(binding) ? bodies : boxes;
        const uint64_t count = binding.recordCount == UINT32_MAX ? total - std::min(size_t{binding.recordFirst}, total)
                                                                 : binding.recordCount;
        const auto size = count * PhysicsDeviceQueryWidths[static_cast<size_t>(binding.field)] * sizeof(uint32_t);
        if (!binding.buffer || size > UINT64_MAX - binding.byteOffset)
            throw std::invalid_argument("Physics state export has an invalid destination");
        for (size_t index = 0; index < sizes.size(); ++index) {
            const auto &prior = bindings[index];
            if ((prior.buffer->GetAllocation() == binding.buffer->GetAllocation() ||
                 prior.buffer->GetWriterStateIdentity() == binding.buffer->GetWriterStateIdentity()) &&
                size && sizes[index] && binding.byteOffset < prior.byteOffset + sizes[index] &&
                prior.byteOffset < binding.byteOffset + size)
                throw std::invalid_argument("Physics state export output ranges overlap");
        }
        sizes.push_back(size);
    }
}

template <class Source>
std::shared_ptr<rhi::PreparedComputeBatch>
PrepareGpuStateExports(const PhysicsGpuRenderPoses &program, const Source &source,
                       const std::vector<PhysicsDeviceQueryOutput> &outputs, const std::vector<size_t> &rows = {})
{
    try {
        if constexpr (std::is_same_v<Source, PhysicsGpuMotionExport>)
            return program.PrepareMotion(source, outputs, rows);
        else
            return program.PrepareBoxes(source, outputs, rows);
    } catch (const std::invalid_argument &error) {
        throw std::invalid_argument(error.what());
    } catch (const std::length_error &error) {
        throw std::invalid_argument(error.what());
    }
}

inline std::array<float, 9> StateExportFloats(PhysicsDeviceQueryField field, const PhysicsBodyMotionState &state,
                                              const PhysicsBoxShapeState &shape)
{
    using Field = PhysicsDeviceQueryField;
    const auto vector = [](glm::vec3 v) { return std::array<float, 9>{v.x, v.y, v.z}; };
    const auto quaternion = [](glm::quat q) { return std::array<float, 9>{q.x, q.y, q.z, q.w}; };
    switch (field) {
    case Field::MotionPosition:
        return vector(state.position);
    case Field::MotionRotation:
        return quaternion(state.rotation);
    case Field::MotionCenterOfMass:
        return vector(state.centerOfMass);
    case Field::MotionLinearVelocity:
        return vector(state.linearVelocity);
    case Field::MotionAngularVelocity:
        return vector(state.angularVelocity);
    case Field::MotionInverseMass:
        return vector(state.inverseMass);
    case Field::MotionInverseInertia: {
        const auto &m = state.inverseInertia;
        return {m[0][0], m[1][0], m[2][0], m[0][1], m[1][1], m[2][1], m[0][2], m[1][2], m[2][2]};
    }
    case Field::ShapeCenter:
        return vector(shape.center);
    case Field::ShapeHalfExtents:
        return vector(shape.halfExtents);
    case Field::ShapeRotation:
        return quaternion(shape.rotation);
    case Field::ShapeFriction:
        return {shape.friction};
    case Field::ShapeBounciness:
        return {shape.bounciness};
    case Field::ShapeBodyIndex:
        break; // This field is packed as an integer.
    }
    throw std::invalid_argument("Physics aggregate export requires a floating point field");
}

inline std::shared_ptr<rhi::PreparedComputeBatch>
PrepareCpuStateExports(const PhysicsRigidbodyStateBatch &batch, const std::vector<uint8_t> &cpuRows,
                       const std::vector<std::vector<PhysicsRigidbodyBoxState>> &boxes,
                       const std::vector<uint64_t> &shapeFirst, const std::vector<PhysicsDeviceQueryOutput> &bindings,
                       bool includeBoxes)
{
    using Field = PhysicsDeviceQueryField;
    if (!bindings.front().buffer)
        throw std::invalid_argument("Physics aggregate export requires a compute destination");
    auto &host = bindings.front().buffer->GetHost();
    std::vector<uint64_t> targetSizes;
    targetSizes.reserve(bindings.size());
    std::vector<rhi::ComputeBufferUpdate> updates;
    for (const auto &binding : bindings) {
        const auto field = static_cast<uint32_t>(binding.field);
        const auto &buffer = binding.buffer;
        if (field >= PhysicsDeviceQueryWidths.size() || !buffer || buffer->IsFrozen() ||
            !host.SharesServicesWith(buffer->GetHost()) || binding.byteOffset % sizeof(uint32_t))
            throw std::invalid_argument("Physics aggregate export field or destination differs from its compute owner");
        const bool motion = binding.field <= Field::MotionInverseInertia;
        if (!motion && !includeBoxes)
            throw std::invalid_argument("Physics aggregate box export requires Box rows");
        const auto &desc = buffer->GetDesc();
        const auto scalar =
            binding.field == Field::ShapeBodyIndex ? rhi::ComputeScalarType::Int32 : rhi::ComputeScalarType::Float32;
        const auto width = PhysicsDeviceQueryWidths[field];
        const auto lanes = width == 9 ? 1u : width;
        const uint64_t count = motion ? batch.states.size() : batch.boxCount;
        const uint64_t bytes = count * width * sizeof(uint32_t);
        const auto offset = binding.byteOffset;
        const auto end = std::min(binding.byteEnd, buffer->GetByteSize());
        if (desc.scalarType != scalar || desc.lanes != lanes || offset > end || bytes > end - offset ||
            offset / sizeof(uint32_t) > UINT32_MAX || count * width > UINT32_MAX - offset / sizeof(uint32_t))
            throw std::invalid_argument("Physics aggregate export destination has invalid type or prefix capacity");
        for (size_t i = 0; i < targetSizes.size(); ++i) {
            const auto &previous = bindings[i];
            if ((previous.buffer->GetWriterStateIdentity() == buffer->GetWriterStateIdentity() ||
                 previous.buffer->GetAllocation() == buffer->GetAllocation()) &&
                bytes && targetSizes[i] && offset < previous.byteOffset + targetSizes[i] &&
                previous.byteOffset < offset + bytes)
                throw std::invalid_argument("Physics aggregate export destination prefixes must not overlap");
        }
        targetSizes.push_back(bytes);

        // Consecutive CPU rows share an upload. GPU rows remain owned by the
        // existing device projection and leave gaps in these byte ranges.
        const size_t firstUpdate = updates.size();
        const size_t rowBytes = width * sizeof(uint32_t);
        const auto append = [&](uint64_t row, const void *value) {
            const auto destination = offset + row * rowBytes;
            if (updates.size() == firstUpdate || updates.back().offset + updates.back().data.size() != destination)
                updates.push_back({buffer, destination, {}});
            const auto *data = static_cast<const uint8_t *>(value);
            auto &bytes = updates.back().data;
            bytes.insert(bytes.end(), data, data + rowBytes);
        };
        for (size_t row = 0; row < cpuRows.size(); ++row) {
            if (!cpuRows[row])
                continue;
            if (motion) {
                const auto values = StateExportFloats(binding.field, batch.states[row], {});
                append(row, values.data());
            } else {
                for (size_t box = 0; box < boxes[row].size(); ++box) {
                    const auto &entry = boxes[row][box];
                    if (binding.field == Field::ShapeBodyIndex)
                        append(shapeFirst[row] + box, &entry.bodyIndex);
                    else {
                        const auto values = StateExportFloats(binding.field, {}, entry.shape);
                        append(shapeFirst[row] + box, values.data());
                    }
                }
            }
        }
    }
    if (updates.empty())
        return {};
    return rhi::PrepareComputeBatch(host, std::move(updates), {});
}

inline uint32_t ColliderBodyIdentity(const Collider &collider)
{
    const auto *obj = collider.GetGameObject();
    const auto *world = (obj && obj->GetScene()) ? obj->GetScene()->GetRuntimeWorld() : nullptr;
    const auto &store = world ? *world->stores.physics : PhysicsECSStore::Instance();
    const auto handle = collider.GetECSHandle();
    if (!store.IsValid(handle))
        return UINT32_MAX;
    const auto actor = store.GetCollider(handle).actorHandle;
    return store.IsValid(actor) ? store.GetActor(actor).bodyId : UINT32_MAX;
}
inline glm::vec4 Rotation(const glm::quat &v)
{
    const float norm = glm::dot(v, v);
    if (!std::isfinite(v.x) || !std::isfinite(v.y) || !std::isfinite(v.z) || !std::isfinite(v.w) ||
        !std::isfinite(norm) || norm <= 1e-12f)
        throw std::invalid_argument("Physics rotation must be finite and nonzero");
    const auto q = glm::normalize(v);
    return {q.x, q.y, q.z, q.w};
}
inline void ValidateRayInput(const glm::vec3 &origin, const glm::vec3 &direction, float maximum)
{
    if (!Finite(origin) || !Finite(direction) || !std::isfinite(maximum) || maximum <= 0 || direction == glm::vec3(0))
        throw std::invalid_argument("Physics ray requires finite inputs, positive distance and nonzero direction");
}

inline physics::inxphygpu::InxPhyGpuQueryVolume QueryVolume(const PhysicsQueryShape &shape, uint32_t layers,
                                                            bool triggers)
{
    using namespace physics::inxphygpu;
    return std::visit(
        [&](const auto &primitive) {
            using Type = std::decay_t<decltype(primitive)>;
            InxPhyGpuQueryVolume native{{{0, 0, 0, 0}, {1, 0, 0, 0}}, {}, Sphere, layers, triggers};
            glm::vec3 center;
            if constexpr (std::is_same_v<Type, PhysicsQueryBox>) {
                center = primitive.center;
                const auto half = Vector(primitive.halfExtents);
                if (half.x <= 0 || half.y <= 0 || half.z <= 0)
                    throw std::invalid_argument("Physics query box requires positive finite half extents");
                const auto rotation = Rotation(primitive.rotation);
                native.pose.rotation = {rotation.w, rotation.x, rotation.y, rotation.z};
                native.size = {half.x, half.y, half.z, std::min({0.05f, half.x, half.y, half.z})};
                native.type = Box;
            } else {
                if (!std::isfinite(primitive.radius) || primitive.radius <= 0)
                    throw std::invalid_argument("Physics query requires a positive finite radius");
                native.size[0] = primitive.radius;
                if constexpr (std::is_same_v<Type, PhysicsQuerySphere>) {
                    center = primitive.center;
                } else {
                    (void)Vector(primitive.point0);
                    (void)Vector(primitive.point1);
                    const auto a = glm::dvec3(primitive.point0), b = glm::dvec3(primitive.point1);
                    center = glm::vec3((a + b) * 0.5);
                    const auto delta = b - a;
                    const double radial = std::hypot(delta.x, delta.y);
                    const double halfLength = std::hypot(radial, delta.z) * 0.5;
                    if (halfLength > std::numeric_limits<float>::max())
                        throw std::invalid_argument("Physics query capsule length exceeds device coordinates");
                    if (halfLength > 0.0) {
                        const double angle = 0.5 * std::atan2(radial, delta.z);
                        const double scale = radial > 0.0 ? std::sin(angle) / radial : 0.0;
                        // The native capsule runs along +Z.
                        native.pose.rotation =
                            radial == 0.0 && delta.z < 0.0
                                ? ModelVector{0, 1, 0, 0}
                                : ModelVector{static_cast<float>(std::cos(angle)), static_cast<float>(-delta.y * scale),
                                              static_cast<float>(delta.x * scale), 0};
                        native.size[1] = static_cast<float>(halfLength);
                        native.type = Capsule;
                    }
                }
            }
            (void)Vector(center);
            native.pose.position = {center.x, center.y, center.z, 0};
            return native;
        },
        shape);
}

inline std::optional<physics::inxphygpu::InxPhyGpuQueryVolume>
CookBoxSweep(const BoxCollider &collider, const glm::vec3 &position, const glm::quat &rotation, uint32_t layers)
{
    (void)Vector(position);
    const auto q = Rotation(rotation);
    TransformECSStore::PhysicsPoseReadScope authored(TransformECSStore::Instance());
    const auto shape = collider.CreateJoltShape();
    if (!shape)
        throw std::runtime_error("Collider geometry is not ready for an explicit geometry query");
    const auto leaves = CollectPhysicsShapeLeaves(*shape, 1);
    if (leaves.empty())
        return std::nullopt;
    const auto &leaf = leaves.front().shape;
    const auto &box = static_cast<const JPH::BoxShape &>(*leaf.mShape);
    const glm::quat world(q.w, q.x, q.y, q.z);
    const glm::quat local(leaf.mShapeRotation.GetW(), leaf.mShapeRotation.GetX(), leaf.mShapeRotation.GetY(),
                          leaf.mShapeRotation.GetZ());
    const auto offset = leaf.mShapePositionCOM + shape->GetCenterOfMass();
    const auto center = position + world * glm::vec3(offset.GetX(), offset.GetY(), offset.GetZ());
    const auto half = box.GetHalfExtent();
    auto result =
        QueryVolume(PhysicsQueryBox{center, {half.GetX(), half.GetY(), half.GetZ()}, world * local}, layers, false);
    result.size[3] = box.GetConvexRadius();
    return result;
}

struct FlagScope
{
    explicit FlagScope(bool &flag) : flag(flag), previous(flag)
    {
        flag = true;
    }
    ~FlagScope()
    {
        flag = previous;
    }
    bool &flag;
    bool previous;
};
inline FrameGpuAvailability Availability(const rhi::ComputeHost &host)
{
    return host.GetQueuePressure().recordingFrames ? FrameGpuAvailability::ForegroundRecording
                                                   : FrameGpuAvailability::Ready;
}
inline ShaderCodeTarget PhysicsShaderTarget(const rhi::ComputeHost &host)
{
    switch (host.device.GetShaderSourceLanguage()) {
    case rhi::ShaderSourceLanguage::SpirV:
        return ShaderCodeTarget::SpirV;
    case rhi::ShaderSourceLanguage::Wgsl:
        return ShaderCodeTarget::Wgsl;
    default:
        throw std::runtime_error("Unsupported physics shader target");
    }
}

inline physics::inxphygpu::ModelWords SceneRayFilter(uint32_t layers, bool triggers)
{
    using namespace physics::inxphygpu;
    return {layers, NoModelIndex, InxPhyGpuRayIncludeStatic | (triggers ? InxPhyGpuRayIncludeTriggers : 0u), 0u};
}

inline physics::inxphygpu::InxPhyGpuRay PackSceneRay(const glm::vec3 &origin, const glm::vec3 &direction, float maximum,
                                                     const physics::inxphygpu::ModelWords &filter)
{
    ValidateRayInput(origin, direction, maximum);
    const auto axis = glm::abs(direction);
    const auto unit = glm::normalize(direction / std::max({axis.x, axis.y, axis.z}));
    return {{origin.x, origin.y, origin.z, maximum}, {unit.x, unit.y, unit.z, 0.0f}, filter};
}

inline std::vector<physics::inxphygpu::InxPhyGpuRay> PackSceneRays(const float *origins, const float *directions,
                                                                   size_t count, float maximum, uint32_t layers,
                                                                   bool triggers)
{
    using namespace physics::inxphygpu;
    std::vector<InxPhyGpuRay> rays;
    rays.reserve(count);
    const auto filter = SceneRayFilter(layers, triggers);
    for (size_t row = 0; row < count; ++row) {
        const auto offset = row * 3;
        const glm::vec3 origin{origins[offset], origins[offset + 1], origins[offset + 2]};
        const glm::vec3 direction{directions[offset], directions[offset + 1], directions[offset + 2]};
        rays.push_back(PackSceneRay(origin, direction, maximum, filter));
    }
    return rays;
}

inline Rigidbody &KinematicBody(const PhysicsActorData &actor)
{
    auto *body = actor.rigidbody;
    if (!body || !body->IsEnabled() || !body->IsKinematic())
        throw std::logic_error("Kinematic movement requires an enabled kinematic Rigidbody");
    return *body;
}

using GpuSceneRuntime = physics::inxphygpu::InxPhyGpuSceneRuntime;
using GpuFixedPublication = physics::inxphygpu::InxPhyGpuFixedPublication;

inline bool NeedsInxPhyGpuTopology(const PhysicsDomain &domain, uint32_t substeps)
{
    return !domain.nativeRuntime || !domain.nativeSetup || domain.nativeNeedsLayout || domain.nativeBodyLayoutDirty ||
           domain.gpuJointLayoutDirty || domain.nativeRuntime->Substeps() != substeps;
}

template <typename SameSchedule>
inline std::vector<std::vector<PhysicsDomain *>> GroupInxPhyGpuModels(const std::vector<PhysicsDomain *> &domains,
                                                                      SameSchedule sameSchedule)
{
    std::vector<std::vector<PhysicsDomain *>> groups;
    for (auto *domain : domains) {
        const auto &model = domain->SetupForGpuAdmission()->model;
        const auto group = std::find_if(groups.begin(), groups.end(), [&](const auto &members) {
            const auto &first = *members.front();
            const auto &other = first.SetupForGpuAdmission()->model;
            return sameSchedule(*domain, first) && (model == other || model->MatchesForBatching(*other));
        });
        if (group == groups.end())
            groups.push_back({domain});
        else
            group->push_back(domain);
    }
    return groups;
}

inline PhysicsDomain::RenderState::Keys CaptureRenderKeys()
{
    const auto &manager = SceneManager::Instance();
    return {manager.GetRenderTransformRevision(), manager.GetMeshRendererVersion(),
            manager.GetRenderMeshMaterialRevision()};
}

inline bool RenderAuthorsCommitted(const PhysicsDomain &domain)
{
    // Open registry and Transform transactions defer their public revisions.
    return !domain.owner.render.rendererRegistryTransactionDirty &&
           !domain.owner.stores.transforms->HasUncommittedPoseWrites();
}
constexpr auto PresentationPoseFields = static_cast<PhysicsStateFields>(
    static_cast<uint32_t>(PhysicsStateFields::Position) | static_cast<uint32_t>(PhysicsStateFields::Rotation));

inline bool ReadsOnlyPose(PhysicsStateFields fields)
{
    return fields != PhysicsStateFields::None &&
           (static_cast<uint32_t>(fields) & ~static_cast<uint32_t>(PresentationPoseFields)) == 0;
}

inline bool CanDeferFixedForces(const PhysicsDomain &domain)
{
    // FixedUpdate authors the upcoming integration. Forces and gravity factors
    // can change motion and sleep state immediately, but do not change the accepted pose.
    const auto &simulation = domain.owner.simulation;
    return domain.UsesGpu() && simulation.fixedExecuting &&
           simulation.fixedPhase == RuntimeWorld::FixedPhase::SceneScripts && !domain.gpuBodyCommands.empty() &&
           std::all_of(domain.gpuBodyCommands.begin(), domain.gpuBodyCommands.end(), [](const auto &entry) {
               return std::holds_alternative<PhysicsBodyCommand::Force>(entry.command.operation) ||
                      std::holds_alternative<PhysicsBodyCommand::GravityFactor>(entry.command.operation);
           });
}

inline float CpuPresentationAlpha(const PhysicsDomain &domain)
{
    const auto &simulation = domain.owner.simulation;
    return !simulation.isPaused && domain.admittedDeltaTime > 0.0f
               ? static_cast<float>(std::clamp(simulation.fixedTimeAccumulator / domain.admittedDeltaTime, 0.0, 1.0))
               : 1.0f;
}
} // namespace physics_world_detail

using namespace physics_world_detail;

struct PhysicsStaticBoundaryModel
{
    explicit PhysicsStaticBoundaryModel(const Transform &transform)
    {
        const auto *obj = transform.GetGameObject();
        auto *world = (obj && obj->GetScene()) ? obj->GetScene()->GetRuntimeWorld() : nullptr;
        auto &tfStore = world ? *world->stores.transforms : TransformECSStore::Instance();
        TransformECSStore::PhysicsPoseReadScope authoring(tfStore);
        position = transform.GetPosition();
        rotation = transform.GetWorldRotation();
    }

    void Hold(PreparedCpuActor actor)
    {
        pending = std::make_unique<PreparedCpuActor>(std::move(actor));
    }
    void ApplyPose(PreparedCpuActor &actor) const
    {
        actor.settings.mPosition = CpuPosition(Vector(position));
        actor.settings.mRotation = CpuRotation(Rotation(rotation));
    }

    glm::vec3 position;
    glm::quat rotation;
    uint64_t positionRevision = 0, rotationRevision = 0;
    // Only a boundary that has not reached its scene backend owns a prepared model here.
    std::unique_ptr<PreparedCpuActor> pending;
};

struct PhysicsWorld::CpuServices
{
    explicit CpuServices(const EngineConfig &config) : execution(config)
    {
    }
    BPLayerInterface layers;
    ObjectVsBPLayerFilter broadphaseFilter;
    ObjectLayerPairFilter pairFilter;
    JoltCpuExecution execution;
};

// Publication work retains its operands and receipt independently of the solver.
struct PhysicsGpuPublicationRequest
{
    struct Receipt
    {
        rhi::ComputeCompletion completion;
        uint64_t frame, gpuGrant, transferGrant, bytes;
    };

    PhysicsGpuWork work;
    std::shared_ptr<rhi::PreparedComputeBatch> preservation;
    std::optional<Receipt> receipt;
    std::exception_ptr error;
    std::weak_ptr<PhysicsParticipantOutput> observation;
    uint64_t id = 0;
    bool cancelled = false;

    [[nodiscard]] bool Pending() const noexcept
    {
        return receipt || (!cancelled && (work.packet || work.continueWork));
    }

    [[nodiscard]] const std::shared_ptr<rhi::PreparedComputeBatch> &Packet() const noexcept
    {
        return preservation ? preservation : work.packet;
    }
};

struct PhysicsDomain::PointerHoverRead
{
    struct Sample
    {
        glm::vec3 origin, direction;
        uint32_t layers;
        uint64_t generation;
        bool operator==(const Sample &other) const noexcept
        {
            return generation == other.generation && layers == other.layers && origin == other.origin &&
                   direction == other.direction;
        }
    };
    Sample sample;
    physics::inxphygpu::InxPhyGpuSceneRayBatch batch;
    std::shared_ptr<PhysicsGpuPublicationRequest> request;
    RaycastHit hit;
};

struct PhysicsWorld::GpuPublicationReader
{
    using Request = PhysicsGpuPublicationRequest;

    GpuPublicationReader(FrameWorkOwner &owner, rhi::ComputeHost &host) : m_owner(owner), m_host(host)
    {
        FrameWorkSource source;
        source.describe = [this] { return Describe(); };
        source.advance = [this](bool gpu, uint64_t token) { return Advance(gpu, token); };
        m_source = owner.AddSource(std::move(source));
    }

    ~GpuPublicationReader()
    {
        m_owner.RemoveSource(m_source);
        for (const auto *queue : {&m_required, &m_observations})
            for (const auto &request : *queue)
                if (request->receipt)
                    request->receipt->completion.Wait();
    }

    [[nodiscard]] std::shared_ptr<Request> Enqueue(PhysicsGpuWork work,
                                                   const std::shared_ptr<PhysicsParticipantOutput> &observation = {})
    {
        auto request = std::make_shared<Request>();
        request->work = std::move(work);
        request->id = m_nextRequest++;
        request->observation = observation;
        auto &queue = observation ? m_observations : m_required;
        queue.push_back(request);
        m_owner.Wake(m_source);
        return request;
    }

    void Run(PhysicsGpuWork work)
    {
        if (!work.packet && !work.continueWork)
            return;
        Request request;
        request.work = std::move(work);
        Focus focus(*this, request);
        try {
            m_owner.DrainRequired(
                m_source, [this] { return Availability(m_host); },
                [this, &request](auto, uint64_t maximum) { return Wait(request, maximum); });
        } catch (...) {
            if (request.receipt)
                request.receipt->completion.Wait();
            throw;
        }
        (void)Ready(request);
    }

    [[nodiscard]] static bool Ready(const Request &request)
    {
        if (request.error)
            std::rethrow_exception(request.error);
        return !request.Pending();
    }

    [[nodiscard]] bool Poll(Request &request)
    {
        if (Ready(request))
            return true;
        Focus focus(*this, request);
        (void)m_owner.AdvanceDependency(m_source, [this] { return Availability(m_host); });
        return Ready(request);
    }

    static void Cancel(std::shared_ptr<Request> &request) noexcept
    {
        if (request) {
            request->cancelled = true;
            if (!request->receipt) {
                request->preservation.reset();
                request->work = {};
            }
        }
        request.reset();
    }

  private:
    struct Focus
    {
        Focus(GpuPublicationReader &reader, Request &request) : reader(reader)
        {
            if (reader.m_focused)
                throw std::logic_error("Physics publication read cannot reenter its source");
            reader.m_focused = &request;
        }
        ~Focus()
        {
            reader.m_focused = nullptr;
            // A focused drain can make the source go to sleep while async work is queued.
            if (!reader.m_required.empty() || !reader.m_observations.empty())
                reader.m_owner.Wake(reader.m_source);
        }
        GpuPublicationReader &reader;
    };

    Request *Current(bool &reserved)
    {
        reserved = true;
        if (m_focused)
            return m_focused;
        while (!m_required.empty() && !m_required.front()->Pending())
            m_required.pop_front();
        if (!m_required.empty())
            return m_required.front().get();
        reserved = false;
        while (!m_observations.empty()) {
            const auto &request = m_observations.front();
            const auto output = request->observation.lock();
            if (request->receipt || (output && !output->IsDone() && request->Pending()))
                return request.get();
            m_observations.pop_front();
        }
        return nullptr;
    }

    FrameWorkFacts Describe()
    {
        FrameWorkFacts facts;
        bool reserved;
        auto *request = Current(reserved);
        if (!request || !request->Pending())
            return facts;
        facts.pending = true;
        if (request->receipt)
            facts.host.ready = request->receipt->completion.IsComplete();
        else if (const auto &packet = request->Packet()) {
            facts.host.ready = packet->RequiresPreparation() || packet->HasPreservationWork();
            facts.gpu.ready = !facts.host.ready;
        } else {
            facts.host.ready = bool(request->work.continueWork);
        }
        facts.host.reserved = facts.gpu.reserved = reserved;
        facts.host.token = facts.gpu.token = request->id;
        return facts;
    }

    bool Advance(bool gpu, uint64_t token)
    {
        bool reserved;
        auto *request = Current(reserved);
        if (!request || request->id != token || !request->Pending())
            return false;
        try {
            return Advance(*request, gpu);
        } catch (...) {
            request->error = std::current_exception();
            request->cancelled = true;
            if (const auto output = request->observation.lock()) {
                try {
                    std::rethrow_exception(request->error);
                } catch (const std::exception &error) {
                    output->Fail(error.what());
                }
            }
            return true;
        }
    }

    bool Advance(Request &request, bool gpu)
    {
        if (gpu) {
            const auto &packet = request.Packet();
            const auto bytes = packet->GetTransferBytes();
            const uint64_t prediction = 4'000 * std::max(uint64_t{1}, packet->GetExecutionSignature().front());
            if (!m_owner.CanAdmitResource(FrameWorkResource::Gpu, prediction, true) ||
                (bytes && !m_owner.CanAdmitResource(FrameWorkResource::Transfer, bytes, true)))
                return false;
            const auto accept = [&] {
                request.receipt.emplace(Request::Receipt{
                    packet->GetCompletion(), m_owner.Opportunity(),
                    m_owner.RecordAcceptedResource(FrameWorkResource::Gpu, prediction),
                    bytes ? m_owner.RecordAcceptedResource(FrameWorkResource::Transfer, bytes) : 0, bytes});
            };
            try {
                if (!packet->TrySubmit())
                    return false;
            } catch (...) {
                if (packet->GetSubmission().IsValid())
                    accept();
                throw;
            }
            accept();
        } else if (request.receipt) {
            const auto &receipt = *request.receipt;
            const auto elapsed = receipt.completion.GetDeviceElapsedNanoseconds();
            m_owner.ObserveResource(FrameWorkResource::Gpu,
                                    elapsed ? static_cast<uint64_t>(*elapsed) : receipt.gpuGrant, receipt.frame,
                                    receipt.gpuGrant);
            m_owner.ObserveResource(FrameWorkResource::Transfer, receipt.bytes, receipt.frame, receipt.transferGrant);
            request.receipt.reset();
            if (request.cancelled) {
                request.preservation.reset();
                request.work = {};
            } else if (request.preservation) {
                request.preservation.reset();
            } else {
                Continue(request);
            }
        } else if (request.work.packet) {
            auto prepared = request.work.packet->PreparePreservation(
                std::max(uint64_t{4}, m_owner.ResourceRemaining(FrameWorkResource::Transfer)), true);
            if (!prepared.ready)
                return false;
            request.preservation = std::move(prepared.copy);
        } else {
            Continue(request);
        }
        return true;
    }

    static void Continue(Request &request)
    {
        auto completed = std::exchange(request.work, {});
        if (completed.continueWork)
            request.work = completed.continueWork();
    }

    FrameWorkWaitResult Wait(Request &request, uint64_t maximum)
    {
        if (!request.receipt)
            if (const auto &packet = request.Packet(); packet && packet->RequiresPreparation())
                if (const auto moved = packet->WaitForPreparation(maximum))
                    return *moved ? FrameWorkWaitResult::Progress : FrameWorkWaitResult::Waiting;
        const auto ticket =
            request.receipt ? request.receipt->completion.GetSubmission() : m_host.Queue().GetCapacityPredecessor();
        if (!ticket.IsValid())
            return FrameWorkWaitResult::Blocked;
        return m_host.Queue().WaitFor(ticket, maximum) ? FrameWorkWaitResult::Progress : FrameWorkWaitResult::Waiting;
    }

    FrameWorkOwner &m_owner;
    rhi::ComputeHost &m_host;
    FrameWorkOwner::SourceId m_source = 0;
    uint64_t m_nextRequest = 1;
    std::deque<std::shared_ptr<Request>> m_required, m_observations;
    Request *m_focused = nullptr;
};

struct PhysicsGpuSceneBatch
{
    std::shared_ptr<physics::inxphygpu::InxPhyGpuSceneRuntime> runtime;
    std::shared_ptr<const physics::inxphygpu::InxPhyGpuSceneModel> model;
    std::shared_ptr<PhysicsGpuSceneBatch> predecessor;
    std::shared_ptr<physics::inxphygpu::InxPhyGpuFixedPublication> completed;
    std::function<void()> begin;
    std::exception_ptr error;
    size_t admissions = 0;
    bool initialize = false;

    [[nodiscard]] bool InFlight() const noexcept
    {
        // A started operation still owns the runtime's receipt if its last World retires.
        return !completed && !error && (admissions != 0 || !begin);
    }

    [[nodiscard]] bool HasExecutionTurn() const noexcept
    {
        return InFlight() && (!predecessor || !predecessor->InFlight());
    }

    [[nodiscard]] bool Ready() const noexcept
    {
        return HasExecutionTurn() && (runtime->IsRetiring() || (initialize ? runtime->HasInitialPublication()
                                                                           : begin || runtime->HasPublication()));
    }
};

struct PhysicsGpuSceneEdit
{
    PhysicsDomain *domain;
    std::vector<PhysicsSceneBodyCommand> commands;
    std::vector<physics::inxphygpu::InxPhyGpuSceneJointUpdate> joints;
    std::vector<physics::inxphygpu::InxPhyGpuSceneImpulseBatch> deviceImpulses;
    std::shared_ptr<PhysicsGpuRenderJob> render;
};

struct PhysicsCpuRaycastEpoch
{
    std::shared_ptr<JoltCpuScene> scene;
    std::shared_lock<std::shared_mutex> read;
    uint64_t generation;

    PhysicsCpuRaycastEpoch(std::shared_ptr<JoltCpuScene> accepted, const std::atomic<uint64_t> &publishedGeneration)
        : scene(std::move(accepted)),
          read(scene ? std::shared_lock(scene->QueryMutex()) : std::shared_lock<std::shared_mutex>{}),
          generation(publishedGeneration.load(std::memory_order_acquire))
    {
    }
};

} // namespace infernux
