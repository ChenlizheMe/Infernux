/**
 * @file BindingPhysics.cpp
 * @brief Python bindings for physics collider components, PhysicsWorld, and raycast API.
 *
 * Registers BoxCollider, SphereCollider, CapsuleCollider, CylinderCollider,
 * RaycastHit, and
 * a "Physics" static
 * class with Raycast/RaycastAll methods.
 */

#include "BindingRegistration.h"
#include "function/renderer/rhi/RhiComputeBuffer.h"
#include "function/renderer/rhi/RhiComputeKernel.h"
#include "function/renderer/rhi/RhiCpuComputeWork.h"
#include "function/scene/ArticulationBody.h"
#include "function/scene/BoxCollider.h"
#include "function/scene/CapsuleCollider.h"
#include "function/scene/Collider.h"
#include "function/scene/Component.h"
#include "function/scene/CylinderCollider.h"
#include "function/scene/DistanceJoint.h"
#include "function/scene/FixedJoint.h"
#include "function/scene/GameObject.h"
#include "function/scene/HeightfieldCollider.h"
#include "function/scene/HingeJoint.h"
#include "function/scene/MeshCollider.h"
#include "function/scene/PhysicsBody.h"
#include "function/scene/Ragdoll.h"
#include "function/scene/Rigidbody.h"
#include "function/scene/SceneManager.h"
#include "function/scene/SixDOFJoint.h"
#include "function/scene/SkeletonInstance.h"
#include "function/scene/SliderJoint.h"
#include "function/scene/SphereCollider.h"
#include "function/scene/SwingTwistJoint.h"
#include "function/scene/TagLayerManager.h"
#include "function/scene/physics/HingeJointBatch.h"
#include "function/scene/physics/PhysicsContactTypes.h"
#include "function/scene/physics/PhysicsDeviceBufferRange.h"
#include "function/scene/physics/PhysicsDeviceQueryOutput.h"
#include "function/scene/physics/PhysicsWorld.h"
#include "function/scene/physics/inxphygpu/InxPhyGpuConstraintAdjoint.h"
#include "function/scene/physics/inxphygpu/InxPhyGpuStepBuilder.h"
#include <glm/glm.hpp>
#include <glm/gtc/quaternion.hpp>

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <iterator>
#include <limits>
#include <optional>
#include <pybind11/numpy.h>
#include <pybind11/pybind11.h>
#include <pybind11/stl.h>
#include <stdexcept>
#include <tuple>
#include <variant>

namespace py = pybind11;

namespace infernux
{

// Forward-declare the registry (defined in BindingScene.cpp)
class ComponentBindingRegistry;

namespace
{
struct RecordedConstraintWorld
{
    std::shared_ptr<const physics::inxphygpu::InxPhyGpuConstraintTape> tape;
    uint32_t world;
    uint64_t fixedStep;
};

std::optional<RecordedConstraintWorld> LatestRecordedConstraintWorld()
{
    uint32_t world = 0;
    uint64_t fixedStep = 0;
    auto tape = PhysicsWorld::Instance().GetInxPhyGpuConstraintTape(world, fixedStep);
    if (!tape)
        return std::nullopt;
    return RecordedConstraintWorld{std::move(tape), world, fixedStep};
}

physics::inxphygpu::detail::StepBuilder InxPhyGpuAdjointBuilder(rhi::ComputeHost &host)
{
    const auto language = host.device.GetShaderSourceLanguage();
    if (language != rhi::ShaderSourceLanguage::SpirV && language != rhi::ShaderSourceLanguage::Wgsl)
        throw std::invalid_argument("Unsupported InxPhyGPU adjoint shader target");
    const auto target = language == rhi::ShaderSourceLanguage::SpirV ? ShaderCodeTarget::SpirV : ShaderCodeTarget::Wgsl;
    return {host, target, 1};
}

auto CreateInxPhyGpuAdjointKernels(rhi::ComputeHost &host, std::string_view module, std::string_view forward,
                                   std::initializer_list<uint32_t> forwardBindings, std::string_view backward,
                                   std::initializer_list<uint32_t> backwardBindings)
{
    auto builder = InxPhyGpuAdjointBuilder(host);
    return std::make_pair(builder.Kernel(module, forward, forwardBindings),
                          builder.Kernel(module, backward, backwardBindings));
}

uint32_t ResolveQueryLayerMask(const std::optional<uint32_t> &mask)
{
    return mask ? *mask : PhysicsWorld::GetDefaultQueryLayerMask();
}

void RequireFinite(const glm::vec3 &value, const char *name)
{
    if (!std::isfinite(value.x) || !std::isfinite(value.y) || !std::isfinite(value.z))
        throw std::invalid_argument(std::string(name) + " must contain finite values");
}

py::array GetPointVelocities(const Rigidbody &body, py::array points, py::array output)
{
    for (const auto &array : {points, output}) {
        if (!array.dtype().is(py::dtype::of<float>()))
            throw py::type_error("Point velocities require float32 NumPy arrays");
        if (array.ndim() != 2 || array.shape(1) != 3 || !(array.flags() & py::array::c_style))
            throw py::value_error("Point velocities require C-contiguous arrays of shape (N, 3)");
    }
    if (points.shape(0) != output.shape(0) || !output.writeable())
        throw py::value_error("Output must be writable and have the same shape as points");

    const auto inputStart = reinterpret_cast<std::uintptr_t>(points.data());
    const auto outputStart = reinterpret_cast<std::uintptr_t>(output.data());
    const auto bytes = static_cast<std::uintptr_t>(points.nbytes());
    if (inputStart != outputStart && inputStart < outputStart + bytes && outputStart < inputStart + bytes)
        throw py::value_error("Points and output may be identical but must not partially overlap");

    const auto *input = static_cast<const float *>(points.data());
    // Validate the public array boundary before writing caller-owned storage.
    for (py::ssize_t i = 0; i < points.size(); ++i)
        if (!std::isfinite(input[i]))
            throw py::value_error("Points must contain finite values");

    const auto linear = body.GetVelocity();
    const auto angular = body.GetAngularVelocity();
    const auto center = body.GetWorldCenterOfMass();
    auto *result = static_cast<float *>(output.mutable_data());
    for (py::ssize_t i = 0; i < points.size(); i += 3) {
        const glm::vec3 point(input[i], input[i + 1], input[i + 2]);
        const auto velocity = linear + glm::cross(angular, point - center);
        result[i] = velocity.x;
        result[i + 1] = velocity.y;
        result[i + 2] = velocity.z;
    }
    return output;
}

void RequireDirectionAndDistance(const glm::vec3 &direction, float maxDistance)
{
    RequireFinite(direction, "direction");
    if (direction.x == 0 && direction.y == 0 && direction.z == 0)
        throw std::invalid_argument("direction must be non-zero");
    if (!std::isfinite(maxDistance) || maxDistance <= 0.0f)
        throw std::invalid_argument("max_distance must be finite and greater than zero");
}

void RequireRaycastBatchInput(const py::array &value, const char *name)
{
    if (!value.dtype().is(py::dtype::of<float>()))
        throw py::type_error(std::string(name) + " must be a float32 NumPy array");
    if (value.ndim() != 2 || value.shape(1) != 3 || !(value.flags() & py::array::c_style))
        throw py::value_error(std::string(name) + " must be a C-contiguous array of shape (N, 3)");
}

template <typename T>
py::array_t<T> RaycastBatchOutput(py::dict &output, const char *name, py::ssize_t count, py::ssize_t lanes = 0)
{
    const auto key = py::str(name);
    if (!output.contains(key))
        throw py::value_error(std::string("Raycast batch output is missing '") + name + "'");
    py::array value = py::cast<py::array>(output[key]);
    const bool correctShape = lanes == 0 ? value.ndim() == 1 : value.ndim() == 2 && value.shape(1) == lanes;
    if (!value.dtype().is(py::dtype::of<T>()) || !(value.flags() & py::array::c_style) || !value.writeable() ||
        !correctShape)
        throw py::value_error(std::string("Raycast batch output '") + name + "' has the wrong writable layout");
    if (value.shape(0) < count)
        throw py::value_error(std::string("Raycast batch output '") + name + "' has insufficient capacity");
    return py::reinterpret_borrow<py::array_t<T>>(value);
}

void RequireDisjointRaycastBatchOutputs(const std::array<py::array, 9> &outputs, py::ssize_t count)
{
    if (count == 0)
        return;
    for (size_t index = 0; index < outputs.size(); ++index) {
        const auto &array = outputs[index];
        const auto begin = reinterpret_cast<uintptr_t>(array.data());
        const auto bytes = static_cast<size_t>(count) * array.itemsize() *
                           (array.ndim() == 2 ? static_cast<size_t>(array.shape(1)) : 1u);
        for (size_t other = 0; other < index; ++other) {
            const auto &previous = outputs[other];
            const auto previousBegin = reinterpret_cast<uintptr_t>(previous.data());
            const auto previousBytes = static_cast<size_t>(count) * previous.itemsize() *
                                       (previous.ndim() == 2 ? static_cast<size_t>(previous.shape(1)) : 1u);
            if (begin < previousBegin + previousBytes && previousBegin < begin + bytes)
                throw py::value_error("Raycast batch output fields must not overlap");
        }
    }
}

const float *ValidateRaycastBatchInputs(const py::array &origins, const py::array &directions, float maxDistance)
{
    RequireRaycastBatchInput(origins, "origins");
    RequireRaycastBatchInput(directions, "directions");
    if (origins.shape(0) != directions.shape(0))
        throw py::value_error("origins and directions must have the same row count");
    if (!std::isfinite(maxDistance) || maxDistance <= 0.0f)
        throw py::value_error("max_distance must be finite and greater than zero");

    const py::ssize_t count = origins.shape(0);
    const auto *originData = static_cast<const float *>(origins.data());
    const auto *directionData = static_cast<const float *>(directions.data());
    static thread_local std::vector<float> normalizedDirections;
    bool directionsAlreadyNormalized = true;
    for (py::ssize_t index = 0; index < count; ++index) {
        const py::ssize_t offset = index * 3;
        const glm::vec3 origin(originData[offset], originData[offset + 1], originData[offset + 2]);
        const glm::vec3 direction(directionData[offset], directionData[offset + 1], directionData[offset + 2]);
        RequireFinite(origin, "origins");
        RequireFinite(direction, "direction");
        const double lengthSq = static_cast<double>(direction.x) * direction.x +
                                static_cast<double>(direction.y) * direction.y +
                                static_cast<double>(direction.z) * direction.z;
        if (lengthSq == 0)
            throw std::invalid_argument("direction must be non-zero");
        directionsAlreadyNormalized = directionsAlreadyNormalized && lengthSq == 1.0;
    }
    const float *normalizedDirectionData = directionData;
    if (!directionsAlreadyNormalized) {
        normalizedDirections.resize(static_cast<size_t>(count) * 3u);
        for (py::ssize_t index = 0; index < count; ++index) {
            const py::ssize_t offset = index * 3;
            const glm::vec3 direction(directionData[offset], directionData[offset + 1], directionData[offset + 2]);
            const double lengthSq = static_cast<double>(direction.x) * direction.x +
                                    static_cast<double>(direction.y) * direction.y +
                                    static_cast<double>(direction.z) * direction.z;
            const double inverseLength = 1.0 / std::sqrt(lengthSq);
            normalizedDirections[static_cast<size_t>(offset)] = direction.x * inverseLength;
            normalizedDirections[static_cast<size_t>(offset + 1)] = direction.y * inverseLength;
            normalizedDirections[static_cast<size_t>(offset + 2)] = direction.z * inverseLength;
        }
        normalizedDirectionData = normalizedDirections.data();
    }

    return normalizedDirectionData;
}

py::dict RaycastBatch(py::array origins, py::array directions, py::dict output, float maxDistance,
                      std::optional<uint32_t> requestedMask, bool queryTriggers, bool profileEnabled)
{
    const uint32_t layerMask = ResolveQueryLayerMask(requestedMask);
    const auto profileNowNs = []() noexcept {
        return static_cast<uint64_t>(
            std::chrono::duration_cast<std::chrono::nanoseconds>(std::chrono::steady_clock::now().time_since_epoch())
                .count());
    };
    const uint64_t validationStartNs = profileEnabled ? profileNowNs() : 0;
    const float *normalizedDirectionData = ValidateRaycastBatchInputs(origins, directions, maxDistance);
    const auto count = origins.shape(0);
    const auto *originData = static_cast<const float *>(origins.data());

    auto hit = RaycastBatchOutput<uint8_t>(output, "hit", count);
    auto point = RaycastBatchOutput<float>(output, "point", count, 3);
    auto normal = RaycastBatchOutput<float>(output, "normal", count, 3);
    auto distance = RaycastBatchOutput<float>(output, "distance", count);
    auto bodyId = RaycastBatchOutput<uint32_t>(output, "body_id", count);
    auto subShapeId = RaycastBatchOutput<uint32_t>(output, "sub_shape_id", count);
    auto triangleIndex = RaycastBatchOutput<uint32_t>(output, "triangle_index", count);
    auto colliderId = RaycastBatchOutput<uint64_t>(output, "collider_id", count);
    auto gameObjectId = RaycastBatchOutput<uint64_t>(output, "game_object_id", count);
    // Each field publishes a different value. Reject aliases before syncing
    // authoring state or writing any caller storage; capacity tails are untouched.
    RequireDisjointRaycastBatchOutputs(
        {hit, point, normal, distance, bodyId, subShapeId, triangleIndex, colliderId, gameObjectId}, count);
    const uint64_t validationEndNs = profileEnabled ? profileNowNs() : 0;

    static thread_local std::vector<RaycastHit> nativeHits;
    static thread_local std::vector<uint8_t> nativeMask;
    nativeHits.resize(static_cast<size_t>(count));
    nativeMask.resize(static_cast<size_t>(count));
    uint64_t queryGeneration = 0;
    RaycastBatchProfile nativeProfile;
    PhysicsWorld &physics = PhysicsWorld::Instance();
    const uint64_t syncStartNs = profileEnabled ? profileNowNs() : 0;
    const bool synchronizedOnOwner = count != 0 && physics.PrepareRaycastBatchQuery();
    const uint64_t syncNs = profileEnabled && synchronizedOnOwner ? profileNowNs() - syncStartNs : 0;
    // GPU queries execute on the engine owner. Publishing author inputs above
    // and decoding the same frozen generation below preserves ordinary return
    // semantics; releasing the GIL does not change the calling thread.
    auto dispatchNative = [&,
                           capturedCpuEpoch = count != 0 ? physics.CaptureCpuRaycastBatchQuery() : nullptr]() mutable {
        // The writer may be waiting with the GIL held. Release the CPU read
        // epoch before gil_scoped_release attempts to reacquire that lock.
        auto cpuEpoch = std::move(capturedCpuEpoch);
        physics.RaycastBatchPublished(originData, normalizedDirectionData, static_cast<size_t>(count), maxDistance,
                                      nativeHits.data(), nativeMask.data(), layerMask, queryTriggers, &queryGeneration,
                                      profileEnabled ? &nativeProfile : nullptr, true, cpuEpoch);
    };
    // The GPU handles the ray lanes. Retain the GIL for short calls to avoid
    // reacquisition latency; large calls let unrelated Python services run.
    constexpr py::ssize_t kReleaseGilRayCount = 65'536;
    if (count >= kReleaseGilRayCount) {
        py::gil_scoped_release release;
        dispatchNative();
    } else {
        dispatchNative();
    }
    if (profileEnabled)
        nativeProfile.snapshotSyncNs = syncNs;

    const uint64_t publishStartNs = profileEnabled ? profileNowNs() : 0;
    auto *hitData = hit.mutable_data();
    auto *pointData = point.mutable_data();
    auto *normalData = normal.mutable_data();
    auto *distanceData = distance.mutable_data();
    auto *bodyIdData = bodyId.mutable_data();
    auto *subShapeIdData = subShapeId.mutable_data();
    auto *triangleIndexData = triangleIndex.mutable_data();
    auto *colliderIdData = colliderId.mutable_data();
    auto *gameObjectIdData = gameObjectId.mutable_data();
    for (py::ssize_t index = 0; index < count; ++index) {
        const RaycastHit &native = nativeHits[static_cast<size_t>(index)];
        const bool didHit = nativeMask[static_cast<size_t>(index)] != 0;
        const py::ssize_t offset = index * 3;
        hitData[index] = didHit ? uint8_t{1} : uint8_t{0};
        pointData[offset] = native.point.x;
        pointData[offset + 1] = native.point.y;
        pointData[offset + 2] = native.point.z;
        normalData[offset] = native.normal.x;
        normalData[offset + 1] = native.normal.y;
        normalData[offset + 2] = native.normal.z;
        distanceData[index] = didHit ? native.distance : std::numeric_limits<float>::infinity();
        bodyIdData[index] = native.bodyId;
        subShapeIdData[index] = native.subShapeId;
        triangleIndexData[index] = native.triangleIndex;
        // The native query epoch has ended before Python publication.  Raw
        // pointers are convenience handles for synchronous C++ callers and
        // may already be retired by another thread; publish identities that
        // were frozen while the synchronized query epoch was held.
        colliderIdData[index] = native.colliderId;
        gameObjectIdData[index] = native.gameObjectId;
    }
    output[py::str("query_generation")] = py::int_(queryGeneration);
    if (profileEnabled) {
        const uint64_t publishNs = profileNowNs() - publishStartNs;
        const uint64_t broadphaseNs =
            nativeProfile.narrowPhaseCpuNs != 0 && nativeProfile.joltQueryCpuNs > nativeProfile.narrowPhaseCpuNs
                ? nativeProfile.joltQueryCpuNs - nativeProfile.narrowPhaseCpuNs
                : 0;
        constexpr double kNsToMs = 1.0 / 1'000'000.0;
        py::dict profile;
        profile["input_validation_ms"] = py::float_((validationEndNs - validationStartNs) * kNsToMs);
        profile["snapshot_sync_ms"] = py::float_(nativeProfile.snapshotSyncNs * kNsToMs);
        profile["snapshot_lock_wait_ms"] = py::float_(nativeProfile.snapshotLockWaitNs * kNsToMs);
        profile["dispatch_wall_ms"] = py::float_(nativeProfile.dispatchWallNs * kNsToMs);
        profile["jolt_query_cpu_ms"] = py::float_(nativeProfile.joltQueryCpuNs * kNsToMs);
        profile["broadphase_filter_lock_cpu_ms"] = py::float_(broadphaseNs * kNsToMs);
        profile["narrowphase_cpu_ms"] = py::float_(nativeProfile.narrowPhaseCpuNs * kNsToMs);
        profile["result_sort_filter_cpu_ms"] = py::float_(nativeProfile.sortFilterCpuNs * kNsToMs);
        profile["hit_publish_cpu_ms"] = py::float_(nativeProfile.hitPublishCpuNs * kNsToMs);
        profile["output_publish_ms"] = py::float_(publishNs * kNsToMs);
        profile["broadphase_candidates"] = py::int_(nativeProfile.broadphaseCandidates);
        profile["narrowphase_hits"] = py::int_(nativeProfile.narrowphaseHits);
        profile["published_hits"] = py::int_(nativeProfile.publishedHits);
        output[py::str("profile")] = std::move(profile);
    } else {
        output.attr("pop")(py::str("profile"), py::none());
    }
    return output;
}

template <typename T>
py::array_t<T> RigidbodyStateArray(py::dict &result, const char *name, const std::vector<py::ssize_t> &shape,
                                   bool create)
{
    const auto key = py::str(name);
    if (!create && !result.contains(key))
        throw py::value_error(std::string("Rigidbody state output is missing '") + name + "'");
    py::array value = create ? py::array(py::array_t<T>(shape)) : py::cast<py::array>(result[key]);
    if (create)
        result[key] = value;
    if (!value.dtype().is(py::dtype::of<T>()) || !(value.flags() & py::array::c_style) || !value.writeable() ||
        reinterpret_cast<uintptr_t>(value.data()) % alignof(T) != 0 ||
        value.ndim() != static_cast<py::ssize_t>(shape.size()))
        throw py::value_error(std::string("Rigidbody state '") + name + "' has the wrong writable layout");
    if (value.shape(0) < shape[0])
        throw py::value_error(std::string("Rigidbody state '") + name + "' has insufficient capacity");
    for (py::ssize_t axis = 1; axis < value.ndim(); ++axis)
        if (value.shape(axis) != shape[static_cast<size_t>(axis)])
            throw py::value_error(std::string("Rigidbody state '") + name + "' has the wrong shape");
    return py::reinterpret_borrow<py::array_t<T>>(value);
}

struct RigidbodyStateField
{
    const char *name;
    PhysicsStateFields field;
    py::ssize_t components;
    std::optional<PhysicsDeviceQueryField> deviceField{};
};

constexpr RigidbodyStateField kRigidbodyStateFields[] = {
    {"position", PhysicsStateFields::Position, 3, PhysicsDeviceQueryField::MotionPosition},
    {"center_of_mass", PhysicsStateFields::CenterOfMass, 3, PhysicsDeviceQueryField::MotionCenterOfMass},
    {"linear_velocity", PhysicsStateFields::LinearVelocity, 3, PhysicsDeviceQueryField::MotionLinearVelocity},
    {"angular_velocity", PhysicsStateFields::AngularVelocity, 3, PhysicsDeviceQueryField::MotionAngularVelocity},
    {"inverse_mass", PhysicsStateFields::InverseMass, 3, PhysicsDeviceQueryField::MotionInverseMass},
    {"rotation", PhysicsStateFields::Rotation, 4, PhysicsDeviceQueryField::MotionRotation},
    {"inverse_inertia", PhysicsStateFields::InverseInertia, 9, PhysicsDeviceQueryField::MotionInverseInertia},
    {"body_id", PhysicsStateFields::BodyId, 1},
    {"shape_revision", PhysicsStateFields::ShapeRevision, 1},
};

void RequireRigidbodyBatchBodies(const std::vector<Rigidbody *> &bodies)
{
    for (const auto *body : bodies)
        if (!body)
            throw py::value_error("rigidbodies must not contain None");
}

using RigidbodyStateSource = std::variant<ObjectHandle, Rigidbody *>;

std::vector<Rigidbody *> ResolveRigidbodyStateSources(const std::vector<RigidbodyStateSource> &sources)
{
    PhysicsWorld::Instance().RequireOwnerThread();
    std::vector<Rigidbody *> bodies;
    bodies.reserve(sources.size());
    for (const auto &source : sources) {
        if (const auto *handle = std::get_if<ObjectHandle>(&source)) {
            // Compare the full identity before reading any physics state. Each
            // input can belong to a different scene, regardless of the current world.
            auto *component = Component::FindByComponentId(handle->id);
            if (!component || !handle->IsValid() || component->GetHandle() != *handle) {
                PyErr_SetString(PyExc_ReferenceError, "Rigidbody is not bound to a live native component");
                throw py::error_already_set();
            }
            auto *body = dynamic_cast<Rigidbody *>(component);
            if (!body)
                throw py::type_error("Rigidbody state requires Rigidbody components");
            bodies.push_back(body);
        } else {
            auto *body = std::get<Rigidbody *>(source);
            if (!body)
                throw py::value_error("rigidbodies must not contain None");
            bodies.push_back(body);
        }
    }
    return bodies;
}

std::vector<const RigidbodyStateField *> SelectRigidbodyStateFields(const py::object &fields, uint32_t &mask)
{
    std::vector<const RigidbodyStateField *> selected;
    if (fields.is_none()) {
        for (const auto &field : kRigidbodyStateFields)
            if (HasPhysicsStateField(PhysicsStateFields::All, field.field))
                selected.push_back(&field);
        mask = static_cast<uint32_t>(PhysicsStateFields::All);
    } else {
        if (py::isinstance<py::str>(fields))
            throw py::type_error("Rigidbody state fields must be a sequence of field names");
        const auto names = py::cast<std::vector<std::string>>(fields);
        if (names.empty())
            throw py::value_error("Rigidbody state fields must not be empty");
        for (const auto &name : names) {
            const auto field = std::find_if(std::begin(kRigidbodyStateFields), std::end(kRigidbodyStateFields),
                                            [&](const auto &candidate) { return name == candidate.name; });
            if (field == std::end(kRigidbodyStateFields))
                throw py::value_error("Unknown Rigidbody state field: " + name);
            const auto bit = static_cast<uint32_t>(field->field);
            if (mask & bit)
                throw py::value_error("Duplicate Rigidbody state field: " + name);
            mask |= bit;
            selected.push_back(field);
        }
    }
    return selected;
}

struct RigidbodyStateArrayWriter
{
    struct Writer
    {
        const RigidbodyStateField *field;
        py::array owner;
        void *data;
    };
    py::dict result;
    py::ssize_t count;
    uint32_t mask = 0;
    std::vector<Writer> writers;

    RigidbodyStateArrayWriter(py::ssize_t rowCount, py::object output, py::object fields) : count(rowCount)
    {
        const auto selected = SelectRigidbodyStateFields(fields, mask);
        Build(output, selected, !fields.is_none());
    }

    RigidbodyStateArrayWriter(py::ssize_t rowCount, py::object output,
                              const std::vector<const RigidbodyStateField *> &selected, bool strict, uint32_t fieldMask)
        : count(rowCount), mask(fieldMask)
    {
        Build(output, selected, strict);
    }

    void Build(const py::object &output, const std::vector<const RigidbodyStateField *> &selected, bool strict)
    {
        const bool create = output.is_none();
        if (!create && !py::isinstance<py::dict>(output))
            throw py::type_error("Rigidbody state output must be a dictionary of writable arrays");
        result = create ? py::dict() : py::reinterpret_borrow<py::dict>(output);
        if (!create && strict && result.size() != selected.size())
            throw py::value_error("Selected Rigidbody state output must contain exactly the requested fields");
        writers.reserve(selected.size());
        for (const auto *field : selected) {
            std::vector<py::ssize_t> shape{count};
            if (field->field == PhysicsStateFields::InverseInertia) {
                shape.push_back(3);
                shape.push_back(3);
            } else if (field->components > 1) {
                shape.push_back(field->components);
            }
            py::array array = field->field == PhysicsStateFields::BodyId
                                  ? py::array(RigidbodyStateArray<uint32_t>(result, field->name, shape, create))
                              : field->field == PhysicsStateFields::ShapeRevision
                                  ? py::array(RigidbodyStateArray<uint64_t>(result, field->name, shape, create))
                                  : py::array(RigidbodyStateArray<float>(result, field->name, shape, create));
            for (const auto &writer : writers) {
                const auto first = reinterpret_cast<uintptr_t>(array.data());
                const auto other = reinterpret_cast<uintptr_t>(writer.owner.data());
                const auto writtenBytes = count * field->components * array.itemsize();
                const auto otherWrittenBytes = count * writer.field->components * writer.owner.itemsize();
                if (writtenBytes && otherWrittenBytes && first < other + otherWrittenBytes &&
                    other < first + writtenBytes)
                    throw py::value_error("Rigidbody state output fields must not overlap");
            }
            auto *data = array.mutable_data();
            writers.push_back({field, std::move(array), data});
        }
    }

    py::dict Write(const std::vector<PhysicsBodyMotionState> &states)
    {
        FillRows(states.size(), [&](size_t row) -> const auto & { return states[row]; });
        return result;
    }

    template <class StateAt> void FillRows(size_t size, StateAt stateAt)
    {
        if (size != static_cast<size_t>(count))
            throw std::logic_error("Rigidbody state batch does not match its requested row count");
        for (py::ssize_t row = 0; row < count; ++row) {
            const auto &state = stateAt(static_cast<size_t>(row));
            for (const auto &writer : writers) {
                const auto field = writer.field->field;
                if (field == PhysicsStateFields::BodyId) {
                    static_cast<uint32_t *>(writer.data)[row] = state.bodyId;
                    continue;
                }
                if (field == PhysicsStateFields::ShapeRevision) {
                    static_cast<uint64_t *>(writer.data)[row] = state.shapeRevision;
                    continue;
                }
                auto *destination = static_cast<float *>(writer.data) + row * writer.field->components;
                const glm::vec3 *vector;
                switch (field) {
                case PhysicsStateFields::Position:
                    vector = &state.position;
                    break;
                case PhysicsStateFields::CenterOfMass:
                    vector = &state.centerOfMass;
                    break;
                case PhysicsStateFields::LinearVelocity:
                    vector = &state.linearVelocity;
                    break;
                case PhysicsStateFields::AngularVelocity:
                    vector = &state.angularVelocity;
                    break;
                case PhysicsStateFields::InverseMass:
                    vector = &state.inverseMass;
                    break;
                case PhysicsStateFields::Rotation:
                    for (int axis = 0; axis < 4; ++axis)
                        destination[axis] = state.rotation[axis];
                    continue;
                case PhysicsStateFields::InverseInertia:
                    for (int axis = 0; axis < 3; ++axis)
                        for (int column = 0; column < 3; ++column)
                            destination[axis * 3 + column] = state.inverseInertia[column][axis];
                    continue;
                default:
                    throw std::logic_error("Invalid Rigidbody state writer");
                }
                for (int axis = 0; axis < 3; ++axis)
                    destination[axis] = (*vector)[axis];
            }
        }
    }

    template <class StateAt> py::dict WriteRows(size_t size, StateAt stateAt)
    {
        FillRows(size, std::move(stateAt));
        return result;
    }
};

py::dict GetRigidbodyStates(const std::vector<RigidbodyStateSource> &sources, py::object output, py::object fields)
{
    RigidbodyStateArrayWriter writer(static_cast<py::ssize_t>(sources.size()), output, fields);
    const auto bodies = ResolveRigidbodyStateSources(sources);
    const auto batch = PhysicsWorld::Instance().GatherRigidbodyStates(
        bodies, static_cast<PhysicsStateFields>(writer.mask), false, true);
    return writer.Write(batch.states);
}

struct CachedRigidbodySequenceSelection
{
    std::vector<PyObject *> wrapperPtrs;
    std::vector<PyTypeObject *> wrapperTypes;
    std::vector<uint8_t> isDirectNative;
    std::vector<ObjectHandle> handles;
    std::shared_ptr<const std::vector<RigidbodyStateSource>> sources;
    std::vector<Rigidbody *> bodies;
    std::vector<const RigidbodyStateField *> selectedFields;
    uint32_t mask = 0;
    bool explicitFields = false;
    PhysicsRigidbodyStateSelection selection;
};

constexpr size_t kRigidbodySequenceCacheSlots = 4;

std::array<CachedRigidbodySequenceSelection, kRigidbodySequenceCacheSlots> &RigidbodySequenceCache()
{
    static std::array<CachedRigidbodySequenceSelection, kRigidbodySequenceCacheSlots> caches;
    return caches;
}

size_t &NextRigidbodySequenceCacheSlot()
{
    static size_t slot = 0;
    return slot;
}

ObjectHandle ExtractWrapperNativeHandle(PyObject *item, uint8_t *outDirectNative = nullptr)
{
    if (py::isinstance<Rigidbody>(py::handle(item))) {
        auto *body = py::cast<Rigidbody *>(py::handle(item));
        if (!body)
            throw py::value_error("rigidbodies must not contain None");
        if (outDirectNative)
            *outDirectNative = 1;
        return body->GetHandle();
    }
    if (outDirectNative)
        *outDirectNative = 0;
    static PyObject *const attrName = PyUnicode_InternFromString("_native_handle");
    PyObject *borrowed = nullptr;
    if (PyObject **dictPtr = _PyObject_GetDictPtr(item)) {
        if (*dictPtr)
            borrowed = PyDict_GetItem(*dictPtr, attrName);
    }
    py::object owned;
    if (!borrowed) {
        PyObject *fetched = PyObject_GetAttr(item, attrName);
        if (!fetched)
            throw py::error_already_set();
        owned = py::reinterpret_steal<py::object>(fetched);
        borrowed = owned.ptr();
    }
    if (borrowed == Py_None) {
        PyErr_Format(PyExc_ReferenceError, "%s is not bound to a live native component", Py_TYPE(item)->tp_name);
        throw py::error_already_set();
    }
    return py::cast<ObjectHandle>(py::handle(borrowed));
}

bool MatchCachedRigidbodySequence(const CachedRigidbodySequenceSelection &cache, PyObject *const *items,
                                  py::ssize_t count, uint32_t mask, bool explicitFields,
                                  const std::vector<const RigidbodyStateField *> &selectedFields)
{
    if (cache.wrapperPtrs.size() != static_cast<size_t>(count) || cache.mask != mask ||
        cache.explicitFields != explicitFields || cache.selectedFields != selectedFields) {
        return false;
    }
    static PyObject *const attrName = PyUnicode_InternFromString("_native_handle");
    for (py::ssize_t i = 0; i < count; ++i) {
        const size_t idx = static_cast<size_t>(i);
        PyObject *item = items[i];
        if (item != cache.wrapperPtrs[idx] || Py_TYPE(item) != cache.wrapperTypes[idx])
            return false;
        Rigidbody *body = cache.bodies[idx];
        const ObjectHandle &expectedHandle = cache.handles[idx];
        if (cache.isDirectNative[idx]) {
            // A Python wrapper address can be reused while the old body
            // is still alive. Check the current binding as well.
            if (py::cast<Rigidbody *>(py::handle(item)) != body)
                return false;
        } else {
            PyObject **dictPtr = _PyObject_GetDictPtr(item);
            PyObject *borrowed = (dictPtr && *dictPtr) ? PyDict_GetItem(*dictPtr, attrName) : nullptr;
            if (!borrowed || borrowed == Py_None || !py::isinstance<ObjectHandle>(py::handle(borrowed)))
                return false;
            const auto &handle = py::cast<const ObjectHandle &>(py::handle(borrowed));
            if (!(handle == expectedHandle))
                return false;
        }
        if (Component::FindByComponentId(expectedHandle.id) != static_cast<Component *>(body) ||
            !(body->GetHandle() == expectedHandle) || !body->IsEnabled() || body->IsDestroyed() ||
            !body->GetGameObject()) {
            return false;
        }
    }
    return true;
}

CachedRigidbodySequenceSelection &
PopulateRigidbodySequenceCache(PhysicsWorld &physics, PyObject *const *items, py::ssize_t count, uint32_t mask,
                               bool explicitFields, const std::vector<const RigidbodyStateField *> &selectedFields)
{
    auto sources = std::make_shared<std::vector<RigidbodyStateSource>>();
    sources->reserve(static_cast<size_t>(count));
    std::vector<ObjectHandle> handles;
    handles.reserve(static_cast<size_t>(count));
    std::vector<Rigidbody *> bodies;
    bodies.reserve(static_cast<size_t>(count));
    std::vector<PyTypeObject *> wrapperTypes;
    wrapperTypes.reserve(static_cast<size_t>(count));
    std::vector<uint8_t> isDirectNative(static_cast<size_t>(count), 0);
    for (py::ssize_t i = 0; i < count; ++i) {
        const size_t idx = static_cast<size_t>(i);
        ObjectHandle handle = ExtractWrapperNativeHandle(items[i], &isDirectNative[idx]);
        handles.push_back(handle);
        wrapperTypes.push_back(Py_TYPE(items[i]));
        sources->emplace_back(handle);
        auto *comp = Component::FindByComponentId(handle.id);
        auto *rb = dynamic_cast<Rigidbody *>(comp);
        if (!rb || !(rb->GetHandle() == handle) || !rb->IsEnabled() || rb->IsDestroyed() || !rb->GetGameObject())
            throw std::invalid_argument("Physics batch requires live enabled Rigidbody components");
        bodies.push_back(rb);
    }
    // A changing contact subset can still be fully present in this tick's
    // observation. Sequence identity only controls reuse of the row mapping.
    CachedRigidbodySequenceSelection next;
    next.selection = physics.SelectRigidbodyStates(bodies, static_cast<PhysicsStateFields>(mask));
    next.wrapperPtrs.assign(items, items + count);
    next.wrapperTypes = std::move(wrapperTypes);
    next.isDirectNative = std::move(isDirectNative);
    next.handles = std::move(handles);
    next.sources = std::move(sources);
    next.bodies = std::move(bodies);
    next.selectedFields = selectedFields;
    next.mask = mask;
    next.explicitFields = explicitFields;

    auto &caches = RigidbodySequenceCache();
    size_t &nextSlot = NextRigidbodySequenceCacheSlot();
    auto &slot = caches[nextSlot];
    nextSlot = (nextSlot + 1) % caches.size();
    slot = std::move(next);
    return slot;
}

py::dict GetRigidbodyStatesSequence(py::object sequence, py::object output, py::object fields)
{
    auto &physics = PhysicsWorld::Instance();
    physics.RequireOwnerThread();
    PyObject *seqPtr = sequence.ptr();
    const bool isFastSeq = PyList_CheckExact(seqPtr) || PyTuple_CheckExact(seqPtr);
    if (!isFastSeq) {
        py::list items(sequence);
        return GetRigidbodyStatesSequence(items, output, fields);
    }
    const py::ssize_t count = PySequence_Fast_GET_SIZE(seqPtr);
    PyObject **items = PySequence_Fast_ITEMS(seqPtr);
    uint32_t mask = 0;
    const auto selectedFields = SelectRigidbodyStateFields(fields, mask);
    const bool explicitFields = !fields.is_none();
    RigidbodyStateArrayWriter writer(count, output, selectedFields, explicitFields, mask);
    if (count == 0) {
        const std::vector<PhysicsBodyMotionState> empty;
        return writer.Write(empty);
    }

    auto &caches = RigidbodySequenceCache();
    for (auto &cache : caches) {
        if (!MatchCachedRigidbodySequence(cache, items, count, mask, explicitFields, selectedFields))
            continue;
        std::optional<std::vector<const PhysicsBodyMotionState *>> states;
        try {
            states = physics.ReadPreparedRigidbodyStates(cache.selection);
        } catch (const std::invalid_argument &) {
            // The wrapper may outlive its previous world or body registration.
            cache.wrapperPtrs.clear();
            break;
        }
        if (states)
            return writer.WriteRows(states->size(), [&](size_t row) -> const auto & { return *(*states)[row]; });
        const auto batch =
            physics.GatherRigidbodyStates(cache.bodies, static_cast<PhysicsStateFields>(mask), false, true);
        return writer.Write(batch.states);
    }

    auto &slot = PopulateRigidbodySequenceCache(physics, items, count, mask, explicitFields, selectedFields);
    if (auto states = physics.ReadPreparedRigidbodyStates(slot.selection))
        return writer.WriteRows(states->size(), [&](size_t row) -> const auto & { return *(*states)[row]; });
    return writer.Write(
        physics.GatherRigidbodyStates(slot.bodies, static_cast<PhysicsStateFields>(mask), false, true).states);
}

struct PreparedRigidbodyStateRead
{
    PhysicsRigidbodyStateSelection selection;
    std::shared_ptr<const std::vector<RigidbodyStateSource>> sources;
    std::vector<const RigidbodyStateField *> fields;
    bool explicitFields = false;

    void Prepare() const
    {
        PhysicsWorld::Instance().PrepareRigidbodyStates(selection);
    }

    py::dict Read(py::object output) const
    {
        const size_t sourceCount = sources ? sources->size() : 0;
        RigidbodyStateArrayWriter writer(static_cast<py::ssize_t>(sourceCount), output, fields, explicitFields,
                                         static_cast<uint32_t>(selection.fields));
        auto &physics = PhysicsWorld::Instance();
        // Array validation has already run. Writing uses only native pointers
        // and cannot replace the owner-thread publication behind the rows.
        if (auto states = physics.ReadPreparedRigidbodyStates(selection))
            return writer.WriteRows(states->size(), [&](size_t row) -> const auto & { return *(*states)[row]; });
        static const std::vector<RigidbodyStateSource> emptySources;
        const auto batch = physics.GatherRigidbodyStates(
            ResolveRigidbodyStateSources(sources ? *sources : emptySources), selection.fields, false, true);
        return writer.Write(batch.states);
    }
};

PreparedRigidbodyStateRead PrepareRigidbodyStates(const std::vector<RigidbodyStateSource> &sources, py::object fields)
{
    PreparedRigidbodyStateRead result;
    uint32_t mask = 0;
    result.fields = SelectRigidbodyStateFields(fields, mask);
    result.explicitFields = !fields.is_none();
    const auto bodies = ResolveRigidbodyStateSources(sources);
    result.selection = PhysicsWorld::Instance().SelectRigidbodyStates(bodies, static_cast<PhysicsStateFields>(mask));
    auto resolvedSources = std::make_shared<std::vector<RigidbodyStateSource>>();
    resolvedSources->reserve(bodies.size());
    for (const auto *body : bodies)
        resolvedSources->emplace_back(body->GetHandle());
    result.sources = std::move(resolvedSources);
    result.Prepare();
    return result;
}

PreparedRigidbodyStateRead PrepareRigidbodyStatesSequence(py::object sequence, py::object fields)
{
    auto &physics = PhysicsWorld::Instance();
    physics.RequireOwnerThread();
    PyObject *seqPtr = sequence.ptr();
    const bool isFastSeq = PyList_CheckExact(seqPtr) || PyTuple_CheckExact(seqPtr);
    if (!isFastSeq) {
        py::list items(sequence);
        return PrepareRigidbodyStatesSequence(items, fields);
    }
    const py::ssize_t count = PySequence_Fast_GET_SIZE(seqPtr);
    PyObject **items = PySequence_Fast_ITEMS(seqPtr);
    uint32_t mask = 0;
    const auto selectedFields = SelectRigidbodyStateFields(fields, mask);
    const bool explicitFields = !fields.is_none();
    if (count == 0) {
        static const auto emptySources = std::make_shared<const std::vector<RigidbodyStateSource>>();
        PreparedRigidbodyStateRead emptyResult;
        emptyResult.fields = selectedFields;
        emptyResult.explicitFields = explicitFields;
        emptyResult.selection = physics.SelectRigidbodyStates({}, static_cast<PhysicsStateFields>(mask));
        emptyResult.sources = emptySources;
        emptyResult.Prepare();
        return emptyResult;
    }

    auto &caches = RigidbodySequenceCache();
    for (auto &cache : caches) {
        if (!MatchCachedRigidbodySequence(cache, items, count, mask, explicitFields, selectedFields))
            continue;
        PreparedRigidbodyStateRead result;
        result.selection = cache.selection;
        result.sources = cache.sources;
        result.fields = selectedFields;
        result.explicitFields = explicitFields;
        try {
            result.Prepare();
            return result;
        } catch (const std::invalid_argument &) {
            cache.wrapperPtrs.clear();
            break;
        }
    }

    auto &slot = PopulateRigidbodySequenceCache(physics, items, count, mask, explicitFields, selectedFields);
    PreparedRigidbodyStateRead result;
    result.selection = slot.selection;
    result.sources = slot.sources;
    result.fields = selectedFields;
    result.explicitFields = explicitFields;
    result.Prepare();
    return result;
}

struct CachedRigidbodyIdSelection
{
    std::vector<uint64_t> componentIds;
    std::vector<ObjectHandle> handles;
    std::shared_ptr<const std::vector<RigidbodyStateSource>> sources;
    std::vector<Rigidbody *> bodies;
    std::vector<const RigidbodyStateField *> selectedFields;
    uint32_t mask = 0;
    bool explicitFields = false;
    PhysicsRigidbodyStateSelection selection;
};

constexpr size_t kRigidbodyIdCacheSlots = 8;

std::array<CachedRigidbodyIdSelection, kRigidbodyIdCacheSlots> &RigidbodyIdCache()
{
    static std::array<CachedRigidbodyIdSelection, kRigidbodyIdCacheSlots> caches;
    return caches;
}

size_t &NextRigidbodyIdCacheSlot()
{
    static size_t slot = 0;
    return slot;
}

bool MatchCachedRigidbodyIds(const CachedRigidbodyIdSelection &cache, const uint64_t *ids, size_t count, uint32_t mask,
                             bool explicitFields, const std::vector<const RigidbodyStateField *> &selectedFields)
{
    if (cache.componentIds.size() != count || cache.mask != mask || cache.explicitFields != explicitFields ||
        cache.selectedFields != selectedFields) {
        return false;
    }
    if (count > 0 && std::memcmp(cache.componentIds.data(), ids, count * sizeof(uint64_t)) != 0)
        return false;
    for (size_t i = 0; i < count; ++i) {
        Rigidbody *body = cache.bodies[i];
        const ObjectHandle &expected = cache.handles[i];
        if (Component::FindByComponentId(ids[i]) != static_cast<Component *>(body) ||
            !(body->GetHandle() == expected) || !body->IsEnabled() || body->IsDestroyed() || !body->GetGameObject()) {
            return false;
        }
    }
    return true;
}

CachedRigidbodyIdSelection &PopulateRigidbodyIdCache(PhysicsWorld &physics, const uint64_t *ids, size_t count,
                                                     uint32_t mask, bool explicitFields,
                                                     const std::vector<const RigidbodyStateField *> &selectedFields)
{
    auto sources = std::make_shared<std::vector<RigidbodyStateSource>>();
    sources->reserve(count);
    std::vector<ObjectHandle> handles;
    handles.reserve(count);
    std::vector<Rigidbody *> bodies;
    bodies.reserve(count);
    for (size_t i = 0; i < count; ++i) {
        auto *comp = Component::FindByComponentId(ids[i]);
        auto *rb = dynamic_cast<Rigidbody *>(comp);
        if (!rb || !rb->IsEnabled() || rb->IsDestroyed() || !rb->GetGameObject())
            throw std::invalid_argument("Physics batch requires live enabled Rigidbody component IDs");
        const ObjectHandle handle = rb->GetHandle();
        handles.push_back(handle);
        sources->emplace_back(handle);
        bodies.push_back(rb);
    }
    CachedRigidbodyIdSelection next;
    next.selection = physics.SelectRigidbodyStates(bodies, static_cast<PhysicsStateFields>(mask));
    next.componentIds.assign(ids, ids + count);
    next.handles = std::move(handles);
    next.sources = std::move(sources);
    next.bodies = std::move(bodies);
    next.selectedFields = selectedFields;
    next.mask = mask;
    next.explicitFields = explicitFields;

    auto &caches = RigidbodyIdCache();
    size_t &nextSlot = NextRigidbodyIdCacheSlot();
    auto &slot = caches[nextSlot];
    nextSlot = (nextSlot + 1) % caches.size();
    slot = std::move(next);
    return slot;
}

PreparedRigidbodyStateRead
PrepareRigidbodyStatesIds(py::array_t<uint64_t, py::array::c_style | py::array::forcecast> componentIds,
                          py::object fields)
{
    auto &physics = PhysicsWorld::Instance();
    physics.RequireOwnerThread();
    if (componentIds.ndim() != 1)
        throw py::value_error("prepare_rigidbody_states_ids: component_ids must be a 1D uint64 array");
    const size_t count = static_cast<size_t>(componentIds.shape(0));
    const uint64_t *ids = componentIds.data();
    uint32_t mask = 0;
    const auto selectedFields = SelectRigidbodyStateFields(fields, mask);
    const bool explicitFields = !fields.is_none();

    py::gil_scoped_release release;
    if (count == 0) {
        static const auto emptySources = std::make_shared<const std::vector<RigidbodyStateSource>>();
        PreparedRigidbodyStateRead emptyResult;
        emptyResult.fields = selectedFields;
        emptyResult.explicitFields = explicitFields;
        emptyResult.selection = physics.SelectRigidbodyStates({}, static_cast<PhysicsStateFields>(mask));
        emptyResult.sources = emptySources;
        emptyResult.Prepare();
        return emptyResult;
    }

    auto &caches = RigidbodyIdCache();
    for (auto &cache : caches) {
        if (!MatchCachedRigidbodyIds(cache, ids, count, mask, explicitFields, selectedFields))
            continue;
        PreparedRigidbodyStateRead result;
        result.selection = cache.selection;
        result.sources = cache.sources;
        result.fields = selectedFields;
        result.explicitFields = explicitFields;
        try {
            result.Prepare();
            return result;
        } catch (const std::invalid_argument &) {
            cache.componentIds.clear();
            break;
        }
    }

    auto &slot = PopulateRigidbodyIdCache(physics, ids, count, mask, explicitFields, selectedFields);
    PreparedRigidbodyStateRead result;
    result.selection = slot.selection;
    result.sources = slot.sources;
    result.fields = selectedFields;
    result.explicitFields = explicitFields;
    result.Prepare();
    return result;
}

py::dict GetRigidbodyStatesIds(py::array_t<uint64_t, py::array::c_style | py::array::forcecast> componentIds,
                               py::object output, py::object fields)
{
    auto &physics = PhysicsWorld::Instance();
    physics.RequireOwnerThread();
    if (componentIds.ndim() != 1)
        throw py::value_error("get_rigidbody_states_ids: component_ids must be a 1D uint64 array");
    const py::ssize_t count = componentIds.shape(0);
    const uint64_t *ids = componentIds.data();
    uint32_t mask = 0;
    const auto selectedFields = SelectRigidbodyStateFields(fields, mask);
    const bool explicitFields = !fields.is_none();
    RigidbodyStateArrayWriter writer(count, output, selectedFields, explicitFields, mask);
    if (count == 0) {
        const std::vector<PhysicsBodyMotionState> empty;
        return writer.Write(empty);
    }

    {
        py::gil_scoped_release release;
        const size_t n = static_cast<size_t>(count);
        auto &caches = RigidbodyIdCache();
        bool filled = false;
        for (auto &cache : caches) {
            if (!MatchCachedRigidbodyIds(cache, ids, n, mask, explicitFields, selectedFields))
                continue;
            std::optional<std::vector<const PhysicsBodyMotionState *>> states;
            try {
                states = physics.ReadPreparedRigidbodyStates(cache.selection);
            } catch (const std::invalid_argument &) {
                cache.componentIds.clear();
                break;
            }
            if (states) {
                writer.FillRows(states->size(), [&](size_t row) -> const auto & { return *(*states)[row]; });
            } else {
                const auto batch =
                    physics.GatherRigidbodyStates(cache.bodies, static_cast<PhysicsStateFields>(mask), false, true);
                writer.FillRows(batch.states.size(), [&](size_t row) -> const auto & { return batch.states[row]; });
            }
            filled = true;
            break;
        }

        if (!filled) {
            auto &slot = PopulateRigidbodyIdCache(physics, ids, n, mask, explicitFields, selectedFields);
            if (auto states = physics.ReadPreparedRigidbodyStates(slot.selection)) {
                writer.FillRows(states->size(), [&](size_t row) -> const auto & { return *(*states)[row]; });
            } else {
                const auto batch =
                    physics.GatherRigidbodyStates(slot.bodies, static_cast<PhysicsStateFields>(mask), false, true);
                writer.FillRows(batch.states.size(), [&](size_t row) -> const auto & { return batch.states[row]; });
            }
        }
    }
    return writer.result;
}

py::object ConfigureRigidbodyBatch(py::object objects,
                                   py::array_t<float, py::array::c_style | py::array::forcecast> localPositions,
                                   py::array_t<float, py::array::c_style | py::array::forcecast> localRotations,
                                   py::array_t<float, py::array::c_style | py::array::forcecast> boxSizes,
                                   py::array_t<float, py::array::c_style | py::array::forcecast> masses,
                                   py::array_t<float, py::array::c_style | py::array::forcecast> drags,
                                   py::array_t<float, py::array::c_style | py::array::forcecast> angularDrags,
                                   py::array_t<float, py::array::c_style | py::array::forcecast> velocities,
                                   py::array_t<float, py::array::c_style | py::array::forcecast> angularVelocities,
                                   py::object names, bool returnBodyIds)
{
    PhysicsWorld::Instance().RequireOwnerThread();
    PyObject *seqPtr = objects.ptr();
    py::list ownedObjects;
    if (!PyList_CheckExact(seqPtr) && !PyTuple_CheckExact(seqPtr)) {
        ownedObjects = py::list(objects);
        seqPtr = ownedObjects.ptr();
    }
    const py::ssize_t count = PySequence_Fast_GET_SIZE(seqPtr);
    PyObject **objItems = PySequence_Fast_ITEMS(seqPtr);

    auto requireShape2 = [count](const py::array &arr, py::ssize_t cols, const char *label) {
        if (arr.ndim() != 2 || arr.shape(0) != count || arr.shape(1) != cols)
            throw py::value_error(std::string("configure_rigidbody_batch: '") + label + "' has wrong shape");
    };
    auto requireShape1 = [count](const py::array &arr, const char *label) {
        if (arr.ndim() != 1 || arr.shape(0) != count)
            throw py::value_error(std::string("configure_rigidbody_batch: '") + label + "' has wrong shape");
    };
    requireShape2(localPositions, 3, "local_positions");
    requireShape2(localRotations, 4, "local_rotations");
    requireShape2(boxSizes, 3, "box_sizes");
    requireShape1(masses, "masses");
    requireShape1(drags, "drags");
    requireShape1(angularDrags, "angular_drags");
    requireShape2(velocities, 3, "velocities");
    requireShape2(angularVelocities, 3, "angular_velocities");

    const bool hasNames = !names.is_none();
    py::list ownedNames;
    PyObject **nameItems = nullptr;
    if (hasNames) {
        PyObject *nameSeq = names.ptr();
        if (!PyList_CheckExact(nameSeq) && !PyTuple_CheckExact(nameSeq)) {
            ownedNames = py::list(names);
            nameSeq = ownedNames.ptr();
        }
        if (PySequence_Fast_GET_SIZE(nameSeq) != count)
            throw py::value_error("configure_rigidbody_batch: 'names' length must match 'objects'");
        nameItems = PySequence_Fast_ITEMS(nameSeq);
    }

    if (count == 0) {
        if (returnBodyIds)
            return py::make_tuple(py::array_t<uint64_t>(py::ssize_t(0)), py::array_t<uint64_t>(py::ssize_t(0)));
        return py::list();
    }

    struct TargetItem
    {
        GameObject *go;
        Transform *transform;
        BoxCollider *box;
        Rigidbody *rb;
        std::string name;
    };
    std::vector<TargetItem> targets;
    targets.reserve(static_cast<size_t>(count));

    const float *posData = localPositions.data();
    const float *rotData = localRotations.data();
    const float *sizeData = boxSizes.data();
    const float *massData = masses.data();
    const float *dragData = drags.data();
    const float *angDragData = angularDrags.data();
    const float *velData = velocities.data();
    const float *angVelData = angularVelocities.data();

    for (py::ssize_t i = 0; i < count; ++i) {
        auto *go = py::cast<GameObject *>(py::handle(objItems[i]));
        if (!go || go->IsDestroying())
            throw py::value_error("configure_rigidbody_batch: all objects must be live GameObjects");
        auto *transform = go->GetTransform();
        auto *box = go->GetComponent<BoxCollider>();
        auto *rb = go->GetComponent<Rigidbody>();
        if (!transform || !box || !rb)
            throw py::value_error(
                "configure_rigidbody_batch: each GameObject must have Transform, BoxCollider, and Rigidbody");

        const size_t idx = static_cast<size_t>(i);
        const float *p = posData + idx * 3;
        const float *r = rotData + idx * 4;
        const float *s = sizeData + idx * 3;
        const float *v = velData + idx * 3;
        const float *w = angVelData + idx * 3;
        if (!std::isfinite(p[0]) || !std::isfinite(p[1]) || !std::isfinite(p[2]) || !std::isfinite(r[0]) ||
            !std::isfinite(r[1]) || !std::isfinite(r[2]) || !std::isfinite(r[3]) || !std::isfinite(s[0]) ||
            !std::isfinite(s[1]) || !std::isfinite(s[2]) || s[0] < 0.001f || s[1] < 0.001f || s[2] < 0.001f ||
            !std::isfinite(massData[idx]) || massData[idx] <= 0.0f || !std::isfinite(dragData[idx]) ||
            dragData[idx] < 0.0f || !std::isfinite(angDragData[idx]) || angDragData[idx] < 0.0f ||
            !std::isfinite(v[0]) || !std::isfinite(v[1]) || !std::isfinite(v[2]) || !std::isfinite(w[0]) ||
            !std::isfinite(w[1]) || !std::isfinite(w[2])) {
            throw py::value_error("configure_rigidbody_batch: non-finite or out-of-range numeric parameter");
        }
        const float qLen2 = r[0] * r[0] + r[1] * r[1] + r[2] * r[2] + r[3] * r[3];
        if (qLen2 <= 1.0e-12f)
            throw py::value_error("configure_rigidbody_batch: local_rotations must be non-zero quaternions");

        std::string itemName;
        if (hasNames)
            itemName = py::cast<std::string>(py::handle(nameItems[i]));
        targets.push_back({go, transform, box, rb, std::move(itemName)});
    }

    if (returnBodyIds) {
        py::array_t<uint64_t> colliderIds(count);
        py::array_t<uint64_t> rigidbodyIds(count);
        uint64_t *colOut = colliderIds.mutable_data();
        uint64_t *rbOut = rigidbodyIds.mutable_data();
        {
            py::gil_scoped_release release;
            for (py::ssize_t i = 0; i < count; ++i) {
                const size_t idx = static_cast<size_t>(i);
                auto &item = targets[idx];
                if (hasNames)
                    item.go->SetName(item.name);
                const float *p = posData + idx * 3;
                const float *r = rotData + idx * 4;
                const float *s = sizeData + idx * 3;
                const float *v = velData + idx * 3;
                const float *w = angVelData + idx * 3;
                item.transform->SetLocalPosition(glm::vec3(p[0], p[1], p[2]));
                item.transform->SetLocalRotation(glm::normalize(glm::quat(r[3], r[0], r[1], r[2])));
                item.box->SetSize(glm::vec3(s[0], s[1], s[2]));
                item.rb->SetMass(massData[idx]);
                item.rb->SetDrag(dragData[idx]);
                item.rb->SetAngularDrag(angDragData[idx]);
                if (!item.go->IsActive())
                    item.go->SetActive(true);
                item.rb->SetVelocity(glm::vec3(v[0], v[1], v[2]));
                item.rb->SetAngularVelocity(glm::vec3(w[0], w[1], w[2]));
                colOut[idx] = item.box->GetComponentID();
                rbOut[idx] = item.rb->GetComponentID();
            }
        }
        return py::make_tuple(std::move(colliderIds), std::move(rigidbodyIds));
    }

    py::list result(count);
    for (py::ssize_t i = 0; i < count; ++i) {
        const size_t idx = static_cast<size_t>(i);
        auto &item = targets[idx];
        if (hasNames)
            item.go->SetName(item.name);
        const float *p = posData + idx * 3;
        const float *r = rotData + idx * 4;
        const float *s = sizeData + idx * 3;
        const float *v = velData + idx * 3;
        const float *w = angVelData + idx * 3;
        item.transform->SetLocalPosition(glm::vec3(p[0], p[1], p[2]));
        item.transform->SetLocalRotation(glm::normalize(glm::quat(r[3], r[0], r[1], r[2])));
        item.box->SetSize(glm::vec3(s[0], s[1], s[2]));
        item.rb->SetMass(massData[idx]);
        item.rb->SetDrag(dragData[idx]);
        item.rb->SetAngularDrag(angDragData[idx]);
        if (!item.go->IsActive())
            item.go->SetActive(true);
        item.rb->SetVelocity(glm::vec3(v[0], v[1], v[2]));
        item.rb->SetAngularVelocity(glm::vec3(w[0], w[1], w[2]));
        PyList_SET_ITEM(result.ptr(), i, PyLong_FromUnsignedLongLong(item.box->GetComponentID()));
    }
    return result;
}

// The public Buffer supplies the allocation, byte offset and logical length of its view.
using ComputeView = std::tuple<std::shared_ptr<rhi::ComputeBuffer>, uint64_t, uint64_t>;

void RequireComputeView(const ComputeView &view, const char *name, rhi::ComputeScalarType scalarType, uint8_t lanes,
                        rhi::ComputeHost *&host)
{
    const auto &[buffer, offset, capacity] = view;
    if (!buffer)
        throw py::value_error(std::string("GPU physics buffer '") + name + "' is closed");
    const auto &desc = buffer->GetDesc();
    const uint64_t stride = lanes * sizeof(uint32_t);
    const auto size = buffer->GetByteSize();
    const bool lanesCompatible = (desc.lanes == lanes) || (desc.lanes == 1);
    if (desc.scalarType != scalarType || !lanesCompatible || offset % stride || offset > size ||
        capacity > (size - offset) / stride)
        throw py::value_error(std::string("GPU physics buffer '") + name + "' has the wrong type or capacity");
    if (host && !host->SharesServicesWith(buffer->GetHost()))
        throw py::value_error("GPU physics buffers must belong to the same compute host");
    host = &buffer->GetHost();
}

PhysicsDeviceBufferRange ComputeOutputRange(py::dict &output, const char *name, rhi::ComputeScalarType scalarType,
                                            uint8_t lanes, uint64_t elementCount, rhi::ComputeHost *&host)
{
    const auto key = py::str(name);
    if (!output.contains(key))
        throw py::value_error(std::string("GPU state output is missing '") + name + "'");
    auto view = py::cast<ComputeView>(output[key]);
    RequireComputeView(view, name, scalarType, lanes, host);
    auto &[buffer, offset, capacity] = view;
    if (buffer->IsFrozen())
        throw py::value_error(std::string("GPU physics output '") + name + "' must be writable");
    const uint64_t stride = lanes * sizeof(uint32_t);
    if (elementCount > capacity)
        throw py::value_error(std::string("GPU state output '") + name + "' has the wrong type or capacity");
    return {std::move(buffer), offset, offset + capacity * stride};
}

PhysicsDeviceQueryOutput ComputeOutput(py::dict &output, const char *name, PhysicsDeviceQueryField field,
                                       rhi::ComputeScalarType scalarType, uint8_t lanes, uint64_t elementCount,
                                       rhi::ComputeHost *&host)
{
    auto range = ComputeOutputRange(output, name, scalarType, lanes, elementCount, host);
    PhysicsDeviceQueryOutput binding{field, std::move(range.buffer)};
    binding.byteOffset = range.byteOffset;
    binding.byteEnd = range.byteEnd;
    return binding;
}

PhysicsDeviceRayOutputs RaycastExports(py::dict &output, uint64_t count, rhi::ComputeHost *&host)
{
    using Scalar = rhi::ComputeScalarType;
    return {
        ComputeOutputRange(output, "point", Scalar::Float32, 3, count, host),
        ComputeOutputRange(output, "normal", Scalar::Float32, 3, count, host),
        ComputeOutputRange(output, "distance", Scalar::Float32, 1, count, host),
        ComputeOutputRange(output, "hit", Scalar::UInt32, 1, count, host),
    };
}

py::dict PublishRaycastInto(py::dict output, uint64_t count, const PhysicsRigidbodyBatchSource &source)
{
    output["world_id"] = source.worldId;
    output["simulation_epoch"] = source.simulationEpoch;
    output["fixed_step_index"] = source.fixedStepIndex;
    output["query_generation"] = source.numericalGeneration;
    output["count"] = count;
    return output;
}

py::dict RaycastInto(py::array origins, py::array directions, py::dict output, float maxDistance,
                     std::optional<uint32_t> requestedMask, bool queryTriggers)
{
    const auto layers = ResolveQueryLayerMask(requestedMask);
    const auto *normalized = ValidateRaycastBatchInputs(origins, directions, maxDistance);
    const auto count = static_cast<uint64_t>(origins.shape(0));
    rhi::ComputeHost *host = nullptr;
    auto exports = RaycastExports(output, count, host);
    return PublishRaycastInto(output, count,
                              PhysicsWorld::Instance().RaycastInto(static_cast<const float *>(origins.data()),
                                                                   normalized, count, maxDistance, exports, layers,
                                                                   queryTriggers));
}

py::dict RaycastFromDevice(const ComputeView &origins, const ComputeView &directions, py::dict output,
                           float maxDistance, std::optional<uint32_t> requestedMask, bool queryTriggers)
{
    if (!std::isfinite(maxDistance) || maxDistance <= 0.0f)
        throw py::value_error("max_distance must be finite and greater than zero");
    const auto count = std::get<2>(origins);
    if (count != std::get<2>(directions))
        throw py::value_error("origins and directions must have the same row count");
    rhi::ComputeHost *host = nullptr;
    const auto operand = [&](const ComputeView &view, const char *name) {
        RequireComputeView(view, name, rhi::ComputeScalarType::Float32, 3, host);
        const auto &[buffer, offset, rows] = view;
        return PhysicsDeviceBufferRange{buffer, offset, offset + rows * 3 * sizeof(float)};
    };
    const auto originView = operand(origins, "origins");
    const auto directionView = operand(directions, "directions");
    auto exports = RaycastExports(output, count, host);
    return PublishRaycastInto(output, count,
                              PhysicsWorld::Instance().RaycastInto(originView, directionView, count, maxDistance,
                                                                   exports, ResolveQueryLayerMask(requestedMask),
                                                                   queryTriggers));
}

std::vector<PhysicsDeviceQueryOutput> RigidbodyStateExports(py::dict output, uint64_t count, rhi::ComputeHost *&host,
                                                            const py::object &fields = py::none())
{
    uint32_t mask = 0;
    const auto selection = SelectRigidbodyStateFields(fields, mask);
    std::vector<PhysicsDeviceQueryOutput> exports;
    exports.reserve(selection.size());
    for (const auto *field : selection) {
        if (!field->deviceField)
            throw py::value_error(std::string("Rigidbody field requires a CPU output: ") + field->name);
        const bool matrix = field->components == 9;
        exports.push_back(ComputeOutput(output, field->name, *field->deviceField, rhi::ComputeScalarType::Float32,
                                        static_cast<uint8_t>(matrix ? 1 : field->components),
                                        matrix ? count * 9 : count, host));
    }
    return exports;
}

void WriteRigidbodyStateBuffers(const std::vector<RigidbodyStateSource> &sources, py::dict output, py::object fields)
{
    rhi::ComputeHost *host = nullptr;
    auto exports = RigidbodyStateExports(output, sources.size(), host, fields);
    const auto bodies = ResolveRigidbodyStateSources(sources);
    (void)PhysicsWorld::Instance().GatherRigidbodyStates(bodies, PhysicsStateFields::All, false, true, exports);
}

py::dict GetContactEvents(double minRelativeSpeed)
{
    if (!std::isfinite(minRelativeSpeed) || minRelativeSpeed < 0.0)
        throw py::value_error("min_relative_speed must be finite and non-negative");
    const auto &events = PhysicsWorld::Instance().GetContactEvents();
    // A consumer interested in moving contacts should not have to marshal
    // the resting manifold. Preserve the published stream for other readers.
    std::vector<const ContactEvent *> moving;
    if (minRelativeSpeed > 0.0) {
        const double limit = minRelativeSpeed * minRelativeSpeed;
        for (const auto &event : events) {
            const glm::dvec3 v(event.relativeVelocity);
            if (glm::dot(v, v) >= limit)
                moving.push_back(&event);
        }
    }
    const py::ssize_t count = static_cast<py::ssize_t>(minRelativeSpeed > 0.0 ? moving.size() : events.size());
    py::array_t<uint8_t> type(count);
    py::array_t<uint32_t> bodyIds({count, py::ssize_t(2)});
    py::array_t<uint32_t> subShapeIds({count, py::ssize_t(2)});
    py::array_t<float> contactPoints({count, py::ssize_t(3)});
    py::array_t<float> contactNormals({count, py::ssize_t(3)});
    py::array_t<float> relativeVelocities({count, py::ssize_t(3)});
    py::array_t<float> contactSeparations(count);

    auto eventTypes = type.mutable_unchecked<1>();
    auto bodies = bodyIds.mutable_unchecked<2>();
    auto subShapes = subShapeIds.mutable_unchecked<2>();
    auto points = contactPoints.mutable_unchecked<2>();
    auto normals = contactNormals.mutable_unchecked<2>();
    auto velocities = relativeVelocities.mutable_unchecked<2>();
    auto separations = contactSeparations.mutable_unchecked<1>();
    py::array_t<uint64_t> colliderIds({count, py::ssize_t(2)}), colliderGenerations({count, py::ssize_t(2)});
    py::array_t<uint32_t> substeps(count), features(count);
    auto colliders = colliderIds.mutable_unchecked<2>();
    auto generations = colliderGenerations.mutable_unchecked<2>();
    auto steps = substeps.mutable_unchecked<1>();
    auto featureValues = features.mutable_unchecked<1>();
    for (py::ssize_t index = 0; index < count; ++index) {
        const auto row = static_cast<size_t>(index);
        const auto &event = minRelativeSpeed > 0.0 ? *moving[row] : events[row];
        colliders(index, 0) = event.colliderIdA;
        colliders(index, 1) = event.colliderIdB;
        generations(index, 0) = event.colliderGenerationA;
        generations(index, 1) = event.colliderGenerationB;
        steps(index) = event.substep;
        featureValues(index) = event.feature;
        eventTypes(index) = static_cast<uint8_t>(event.type);
        separations(index) = event.contactSeparation;
        bodies(index, 0) = event.bodyIdA;
        bodies(index, 1) = event.bodyIdB;
        subShapes(index, 0) = event.subShapeIdA;
        subShapes(index, 1) = event.subShapeIdB;
        for (int axis = 0; axis < 3; ++axis) {
            points(index, axis) = event.contactPoint[axis];
            normals(index, axis) = event.contactNormal[axis];
            velocities(index, axis) = event.relativeVelocity[axis];
        }
    }

    const auto identity = PhysicsWorld::Instance().GetContactStreamIdentity();
    py::dict result;
    result["world_id"] = identity.worldId;
    result["simulation_epoch"] = identity.simulationEpoch;
    result["fixed_step_index"] = identity.fixedStepIndex;
    result["collider_ids"] = std::move(colliderIds);
    result["collider_generations"] = std::move(colliderGenerations);
    result["substep"] = std::move(substeps);
    result["feature"] = std::move(features);
    result["type"] = std::move(type);
    result["body_ids"] = std::move(bodyIds);
    result["sub_shape_ids"] = std::move(subShapeIds);
    result["contact_point"] = std::move(contactPoints);
    result["contact_normal"] = std::move(contactNormals);
    result["relative_velocity"] = std::move(relativeVelocities);
    result["contact_separation"] = std::move(contactSeparations);
    return result;
}

py::dict GetContactImpulses()
{
    const auto &impulses = PhysicsWorld::Instance().GetContactImpulses();
    const py::ssize_t count = static_cast<py::ssize_t>(impulses.size());
    py::array_t<uint32_t> bodyIds({count, py::ssize_t(2)});
    py::array_t<uint32_t> subShapeIds({count, py::ssize_t(2)});
    py::array_t<float> points({count, py::ssize_t(3)});
    py::array_t<float> normals({count, py::ssize_t(3)});
    py::array_t<float> values({count, py::ssize_t(3)});
    auto bodies = bodyIds.mutable_unchecked<2>();
    auto subShapes = subShapeIds.mutable_unchecked<2>();
    auto pointValues = points.mutable_unchecked<2>();
    auto normalValues = normals.mutable_unchecked<2>();
    auto impulseValues = values.mutable_unchecked<2>();
    for (py::ssize_t index = 0; index < count; ++index) {
        const auto &impulse = impulses[static_cast<size_t>(index)];
        bodies(index, 0) = impulse.bodyIdA;
        bodies(index, 1) = impulse.bodyIdB;
        subShapes(index, 0) = impulse.subShapeIdA;
        subShapes(index, 1) = impulse.subShapeIdB;
        for (int axis = 0; axis < 3; ++axis) {
            pointValues(index, axis) = impulse.contactPoint[axis];
            normalValues(index, axis) = impulse.contactNormal[axis];
            impulseValues(index, axis) = impulse.impulse[axis];
        }
    }
    py::array_t<uint64_t> colliderIds({count, py::ssize_t(2)}), colliderGenerations({count, py::ssize_t(2)});
    py::array_t<uint32_t> substeps(count), features(count);
    auto colliders = colliderIds.mutable_unchecked<2>();
    auto generations = colliderGenerations.mutable_unchecked<2>();
    auto steps = substeps.mutable_unchecked<1>();
    auto featureValues = features.mutable_unchecked<1>();
    for (py::ssize_t index = 0; index < count; ++index) {
        const auto &record = impulses[static_cast<size_t>(index)];
        colliders(index, 0) = record.colliderIdA;
        colliders(index, 1) = record.colliderIdB;
        generations(index, 0) = record.colliderGenerationA;
        generations(index, 1) = record.colliderGenerationB;
        steps(index) = record.substep;
        featureValues(index) = record.feature;
    }
    py::array_t<uint32_t> pointIndices(count);
    auto pointIndexValues = pointIndices.mutable_unchecked<1>();
    for (py::ssize_t index = 0; index < count; ++index)
        pointIndexValues(index) = impulses[static_cast<size_t>(index)].pointIndex;
    const auto identity = PhysicsWorld::Instance().GetContactStreamIdentity();
    py::dict result;
    result["world_id"] = identity.worldId;
    result["simulation_epoch"] = identity.simulationEpoch;
    result["fixed_step_index"] = identity.fixedStepIndex;
    result["collider_ids"] = std::move(colliderIds);
    result["collider_generations"] = std::move(colliderGenerations);
    result["substep"] = std::move(substeps);
    result["feature"] = std::move(features);
    result["body_ids"] = std::move(bodyIds);
    result["sub_shape_ids"] = std::move(subShapeIds);
    result["contact_point"] = std::move(points);
    result["contact_normal"] = std::move(normals);
    result["impulse"] = std::move(values);
    result["point_index"] = std::move(pointIndices);
    return result;
}

py::array BoxStateArray(py::dict &result, const char *name, const py::dtype &dtype, py::ssize_t count,
                        const std::vector<py::ssize_t> &tail, bool create)
{
    std::vector<py::ssize_t> shape{count};
    shape.insert(shape.end(), tail.begin(), tail.end());
    py::array value;
    const auto key = py::str(name);
    if (create) {
        value = py::array(dtype, shape);
        result[key] = value;
    } else {
        if (!result.contains(key))
            throw py::value_error(std::string("Box collider state output is missing '") + name + "'");
        value = py::cast<py::array>(result[key]);
        if (value.ndim() != static_cast<py::ssize_t>(shape.size()) || value.shape(0) < count)
            throw py::value_error(std::string("Box collider state '") + name + "' has insufficient capacity");
        for (py::ssize_t axis = 1; axis < value.ndim(); ++axis)
            if (value.shape(axis) != shape[static_cast<size_t>(axis)])
                throw py::value_error(std::string("Box collider state '") + name + "' has the wrong shape");
    }
    if (!value.dtype().is(dtype) || !(value.flags() & py::array::c_style) || !value.writeable())
        throw py::value_error(std::string("Box collider state '") + name + "' has the wrong writable layout");
    return value;
}

py::dict WriteRigidbodyBoxArrays(const std::vector<PhysicsRigidbodyBoxState> &entries, py::object output)
{
    const auto count = static_cast<py::ssize_t>(entries.size());
    const bool create = output.is_none();
    if (!create && !py::isinstance<py::dict>(output))
        throw py::type_error("Box collider state output must be a dictionary of writable arrays");
    py::dict result = create ? py::dict() : py::reinterpret_borrow<py::dict>(output);
    auto bodyIndexArray = BoxStateArray(result, "body_index", py::dtype::of<int32_t>(), count, {}, create);
    auto centerArray = BoxStateArray(result, "center", py::dtype::of<float>(), count, {3}, create);
    auto rotationArray = BoxStateArray(result, "rotation", py::dtype::of<float>(), count, {4}, create);
    auto extentsArray = BoxStateArray(result, "half_extents", py::dtype::of<float>(), count, {3}, create);
    auto frictionArray = BoxStateArray(result, "friction", py::dtype::of<float>(), count, {}, create);
    auto bounceArray = BoxStateArray(result, "bounciness", py::dtype::of<float>(), count, {}, create);

    auto indices = bodyIndexArray.mutable_unchecked<int32_t, 1>();
    auto centers = centerArray.mutable_unchecked<float, 2>();
    auto rotations = rotationArray.mutable_unchecked<float, 2>();
    auto extents = extentsArray.mutable_unchecked<float, 2>();
    auto frictions = frictionArray.mutable_unchecked<float, 1>();
    auto bounces = bounceArray.mutable_unchecked<float, 1>();
    for (py::ssize_t row = 0; row < count; ++row) {
        const auto &entry = entries[static_cast<size_t>(row)];
        const auto &worldCenter = entry.shape.center;
        const auto &worldRotation = entry.shape.rotation;
        const auto &halfExtents = entry.shape.halfExtents;
        indices(row) = static_cast<int32_t>(entry.bodyIndex);
        for (int axis = 0; axis < 3; ++axis) {
            centers(row, axis) = worldCenter[axis];
            extents(row, axis) = halfExtents[axis];
        }
        rotations(row, 0) = worldRotation.x;
        rotations(row, 1) = worldRotation.y;
        rotations(row, 2) = worldRotation.z;
        rotations(row, 3) = worldRotation.w;
        frictions(row) = entry.shape.friction;
        bounces(row) = entry.shape.bounciness;
    }
    result[py::str("count")] = count;
    return result;
}

py::dict GetRigidbodyBoxStates(const std::vector<RigidbodyStateSource> &sources, py::object output, bool queryTriggers)
{
    const auto bodies = ResolveRigidbodyStateSources(sources);
    const auto batch =
        PhysicsWorld::Instance().GatherRigidbodyStates(bodies, PhysicsStateFields::None, true, queryTriggers);
    return WriteRigidbodyBoxArrays(batch.boxes, output);
}

std::vector<PhysicsDeviceQueryOutput> RigidbodyBoxExports(py::dict output, rhi::ComputeHost *&host)
{
    using Field = PhysicsDeviceQueryField;
    using Scalar = rhi::ComputeScalarType;
    // The device collector determines the exact Box prefix. The common export
    // continuation validates that prefix against every retained target capacity.
    return {
        ComputeOutput(output, "body_index", Field::ShapeBodyIndex, Scalar::Int32, 1, 0, host),
        ComputeOutput(output, "center", Field::ShapeCenter, Scalar::Float32, 3, 0, host),
        ComputeOutput(output, "rotation", Field::ShapeRotation, Scalar::Float32, 4, 0, host),
        ComputeOutput(output, "half_extents", Field::ShapeHalfExtents, Scalar::Float32, 3, 0, host),
        ComputeOutput(output, "friction", Field::ShapeFriction, Scalar::Float32, 1, 0, host),
        ComputeOutput(output, "bounciness", Field::ShapeBounciness, Scalar::Float32, 1, 0, host),
    };
}

uint64_t WriteRigidbodyBoxStateBuffers(const std::vector<RigidbodyStateSource> &sources, py::dict output,
                                       bool queryTriggers)
{
    rhi::ComputeHost *host = nullptr;
    auto exports = RigidbodyBoxExports(output, host);
    const auto bodies = ResolveRigidbodyStateSources(sources);
    return PhysicsWorld::Instance()
        .GatherRigidbodyStates(bodies, PhysicsStateFields::None, true, queryTriggers, exports)
        .boxCount;
}

uint64_t WriteRigidbodyStateAndBoxStateBuffers(const std::vector<RigidbodyStateSource> &sources, py::dict stateOutput,
                                               py::dict boxOutput, bool queryTriggers)
{
    rhi::ComputeHost *host = nullptr;
    auto exports = RigidbodyStateExports(stateOutput, sources.size(), host);
    auto boxes = RigidbodyBoxExports(boxOutput, host);
    exports.insert(exports.end(), std::make_move_iterator(boxes.begin()), std::make_move_iterator(boxes.end()));
    const auto bodies = ResolveRigidbodyStateSources(sources);
    return PhysicsWorld::Instance()
        .GatherRigidbodyStates(bodies, PhysicsStateFields::All, true, queryTriggers, exports)
        .boxCount;
}

void RequireRigidbodyQueryBounds(const glm::vec3 &minimum, const glm::vec3 &maximum)
{
    RequireFinite(minimum, "minimum");
    RequireFinite(maximum, "maximum");
    if (minimum.x > maximum.x || minimum.y > maximum.y || minimum.z > maximum.z)
        throw py::value_error("minimum must not exceed maximum on any axis");
}

py::list RigidbodyBatchObjects(const PhysicsRigidbodyStateBatch &batch)
{
    py::list result;
    for (auto *body : batch.bodies)
        result.append(py::cast(body, py::return_value_policy::reference));
    return result;
}

py::tuple QueryRigidbodyBoxStateBuffers(const glm::vec3 &minimum, const glm::vec3 &maximum,
                                        std::optional<uint32_t> requestedMask, bool queryTriggers, py::dict output)
{
    const uint32_t layerMask = ResolveQueryLayerMask(requestedMask);
    RequireRigidbodyQueryBounds(minimum, maximum);
    rhi::ComputeHost *host = nullptr;
    auto exports = RigidbodyBoxExports(output, host);
    const auto batch = PhysicsWorld::Instance().GatherRigidbodyStatesInBounds(
        minimum, maximum, layerMask, queryTriggers, PhysicsStateFields::None, true, exports);
    return py::make_tuple(RigidbodyBatchObjects(batch), batch.boxCount);
}

py::tuple QueryRigidbodyStateAndBoxStateBuffers(const glm::vec3 &minimum, const glm::vec3 &maximum,
                                                std::optional<uint32_t> requestedMask, bool queryTriggers,
                                                py::dict stateOutput, py::dict boxOutput)
{
    const uint32_t layerMask = ResolveQueryLayerMask(requestedMask);
    RequireRigidbodyQueryBounds(minimum, maximum);
    rhi::ComputeHost *host = nullptr;
    auto exports = RigidbodyStateExports(stateOutput, 0, host);
    auto boxes = RigidbodyBoxExports(boxOutput, host);
    exports.insert(exports.end(), std::make_move_iterator(boxes.begin()), std::make_move_iterator(boxes.end()));
    const auto batch = PhysicsWorld::Instance().GatherRigidbodyStatesInBounds(
        minimum, maximum, layerMask, queryTriggers, PhysicsStateFields::All, true, exports);
    return py::make_tuple(RigidbodyBatchObjects(batch), batch.boxCount);
}

py::tuple QueryRigidbodyStateAndBoxStateArrays(const glm::vec3 &minimum, const glm::vec3 &maximum,
                                               std::optional<uint32_t> requestedMask, bool queryTriggers,
                                               py::dict stateOutput, py::dict boxOutput)
{
    const uint32_t layerMask = ResolveQueryLayerMask(requestedMask);
    RequireRigidbodyQueryBounds(minimum, maximum);
    const auto batch = PhysicsWorld::Instance().GatherRigidbodyStatesInBounds(
        minimum, maximum, layerMask, queryTriggers, PhysicsStateFields::All, true);
    RigidbodyStateArrayWriter writer(static_cast<py::ssize_t>(batch.states.size()), stateOutput, py::none());
    writer.Write(batch.states);
    WriteRigidbodyBoxArrays(batch.boxes, boxOutput);
    return py::make_tuple(RigidbodyBatchObjects(batch), batch.boxCount);
}

void ResetRigidbodies(const std::vector<Rigidbody *> &bodies, const py::dict &input)
{
    constexpr const char *names[]{"position", "rotation", "linear_velocity", "angular_velocity"};
    const auto count = static_cast<py::ssize_t>(bodies.size());
    if (input.size() != 4)
        throw py::value_error("reset state requires position, rotation, linear_velocity and angular_velocity");
    std::array<py::array, 4> arrays;
    for (size_t i = 0; i < arrays.size(); ++i) {
        const auto *name = names[i];
        if (!input.contains(name) || !py::isinstance<py::array>(input[name]))
            throw py::type_error(std::string("reset field must be a NumPy array: ") + name);
        arrays[i] = py::reinterpret_borrow<py::array>(input[name]);
        const auto &array = arrays[i];
        if (!array.dtype().is(py::dtype::of<float>()) || !(array.flags() & py::array::c_style) || array.ndim() != 2 ||
            array.shape(0) != count || array.shape(1) != (i == 1 ? 4 : 3) ||
            reinterpret_cast<uintptr_t>(array.data()) % alignof(float))
            throw py::value_error(std::string("reset field requires contiguous float32 shape (N,") +
                                  (i == 1 ? "4): " : "3): ") + name);
    }
    std::vector<PhysicsBodyMotionState> states(static_cast<size_t>(count));
    for (py::ssize_t row = 0; row < count; ++row) {
        auto &state = states[static_cast<size_t>(row)];
        const auto vector = [&](size_t field) {
            const auto *v = static_cast<const float *>(arrays[field].data()) + 3 * row;
            return glm::vec3(v[0], v[1], v[2]);
        };
        state.position = vector(0);
        const auto *q = static_cast<const float *>(arrays[1].data()) + 4 * row;
        state.rotation = glm::quat(q[3], q[0], q[1], q[2]);
        state.linearVelocity = vector(2);
        state.angularVelocity = vector(3);
    }
    Rigidbody::ResetMotionStates(bodies, std::move(states));
}

void ApplyRigidbodyImpulseValues(const std::vector<Rigidbody *> &bodies, const float *linear, const float *angular,
                                 const uint32_t *expectedBodyIds = nullptr,
                                 const uint64_t *expectedShapeRevisions = nullptr)
{
    const auto count = static_cast<py::ssize_t>(bodies.size());
    for (py::ssize_t i = 0; i < count * 3; ++i)
        if (!std::isfinite(linear[i]) || !std::isfinite(angular[i]))
            throw py::value_error("Impulse buffers must contain finite values");
    // Reject invalid public input before any body receives feedback.
    const auto fields = expectedShapeRevisions ? PhysicsStateFields::ShapeRevision : PhysicsStateFields::None;
    RequireRigidbodyBatchBodies(bodies);
    const auto batch = PhysicsWorld::Instance().GatherRigidbodyStates(bodies, fields, false, true);
    for (py::ssize_t row = 0; row < count; ++row) {
        const auto &state = batch.states[static_cast<size_t>(row)];
        if (expectedBodyIds && state.bodyId != expectedBodyIds[row])
            throw py::value_error("Rigidbody feedback body identity has changed");
        if (expectedShapeRevisions && state.shapeRevision != expectedShapeRevisions[row])
            throw py::value_error("Rigidbody feedback shape has changed");
    }
    for (py::ssize_t row = 0; row < count; ++row) {
        const auto offset = static_cast<size_t>(row) * 3;
        const glm::vec3 impulse(linear[offset], linear[offset + 1], linear[offset + 2]);
        const glm::vec3 torque(angular[offset], angular[offset + 1], angular[offset + 2]);
        if (impulse != glm::vec3(0.0f))
            bodies[row]->AddForce(impulse, ForceMode::Impulse);
        if (torque != glm::vec3(0.0f))
            bodies[row]->AddTorque(torque, ForceMode::Impulse);
    }
}

template <typename T> py::array_t<T> ExpectedRigidbodyIdentity(py::object value, py::ssize_t count, const char *name)
{
    if (!py::isinstance<py::array>(value))
        throw py::type_error(std::string(name) + " must be a NumPy array");
    auto array = py::reinterpret_borrow<py::array>(value);
    if (!array.dtype().is(py::dtype::of<T>()) || !(array.flags() & py::array::c_style) || array.ndim() != 1 ||
        reinterpret_cast<uintptr_t>(array.data()) % alignof(T) != 0 || array.shape(0) != count)
        throw py::value_error(std::string(name) + " must have the exact integer dtype and shape (body_count,)");
    return py::reinterpret_borrow<py::array_t<T>>(array);
}

void ApplyRigidbodyImpulses(const std::vector<Rigidbody *> &bodies,
                            const py::array_t<float, py::array::c_style> &linear,
                            const py::array_t<float, py::array::c_style> &angular, py::object expectedBodyIds,
                            py::object expectedShapeRevisions)
{
    const auto count = static_cast<py::ssize_t>(bodies.size());
    for (const auto &array : {linear, angular})
        if (array.ndim() != 2 || array.shape(0) != count || array.shape(1) != 3 ||
            reinterpret_cast<uintptr_t>(array.data()) % alignof(float) != 0)
            throw py::value_error("Impulse arrays require aligned shape (body_count, 3)");
    if (!expectedShapeRevisions.is_none() && expectedBodyIds.is_none())
        throw py::value_error("expected_shape_revisions requires expected_body_ids");
    // The original Python arguments retain these arrays through the full call.
    py::array_t<uint32_t> expectedIdsArray;
    py::array_t<uint64_t> expectedRevisionsArray;
    const uint32_t *ids = nullptr;
    const uint64_t *revisions = nullptr;
    if (!expectedBodyIds.is_none()) {
        expectedIdsArray = ExpectedRigidbodyIdentity<uint32_t>(expectedBodyIds, count, "expected_body_ids");
        ids = expectedIdsArray.data();
    }
    if (!expectedShapeRevisions.is_none()) {
        expectedRevisionsArray =
            ExpectedRigidbodyIdentity<uint64_t>(expectedShapeRevisions, count, "expected_shape_revisions");
        revisions = expectedRevisionsArray.data();
    }
    ApplyRigidbodyImpulseValues(bodies, linear.data(), angular.data(), ids, revisions);
}

void ApplyRigidbodyPackedImpulseBuffer(const std::vector<Rigidbody *> &bodies,
                                       const std::shared_ptr<rhi::ComputeBuffer> &packed, uint64_t byteOffset,
                                       py::object expectedBodyIds, py::object expectedShapeRevisions)
{
    if (!packed)
        throw py::value_error("Impulse buffer must not be None");
    if (!expectedShapeRevisions.is_none() && expectedBodyIds.is_none())
        throw py::value_error("expected_shape_revisions requires expected_body_ids");
    RequireRigidbodyBatchBodies(bodies);
    const auto count = static_cast<py::ssize_t>(bodies.size());
    py::array_t<uint32_t> expectedIdsArray;
    py::array_t<uint64_t> expectedRevisionsArray;
    const uint32_t *ids = nullptr;
    const uint64_t *revisions = nullptr;
    if (!expectedBodyIds.is_none()) {
        expectedIdsArray = ExpectedRigidbodyIdentity<uint32_t>(expectedBodyIds, count, "expected_body_ids");
        ids = expectedIdsArray.data();
    }
    if (!expectedShapeRevisions.is_none()) {
        expectedRevisionsArray =
            ExpectedRigidbodyIdentity<uint64_t>(expectedShapeRevisions, count, "expected_shape_revisions");
        revisions = expectedRevisionsArray.data();
    }
    PhysicsWorld::Instance().ApplyDeviceImpulses(bodies, packed, static_cast<size_t>(byteOffset), ids, revisions);
}

void ApplyRigidbodyImpulseBuffers(const std::vector<Rigidbody *> &bodies,
                                  const std::shared_ptr<rhi::ComputeBuffer> &linear,
                                  const std::shared_ptr<rhi::ComputeBuffer> &angular)
{
    if (!linear || !angular)
        throw py::value_error("Impulse buffers must not be None");
    const auto count = static_cast<uint64_t>(bodies.size());
    for (const auto &buffer : {linear, angular}) {
        const auto &desc = buffer->GetDesc();
        if (desc.scalarType != rhi::ComputeScalarType::Float32 || desc.lanes != 3 || desc.elementCount < count)
            throw py::value_error("Impulse GPU buffers must be float32 vector3 with body-count capacity");
    }
    if (!linear->GetHost().SharesServicesWith(angular->GetHost()))
        throw py::value_error("Impulse GPU buffers must belong to the same compute host");
    if (count == 0)
        return;
    RequireRigidbodyBatchBodies(bodies);
    const auto byteSize = count * sizeof(float) * 3;
    const auto values = rhi::ReadComputeBatch(linear->GetHost(), {{linear, 0, byteSize}, {angular, 0, byteSize}});
    std::vector<float> linearValues(static_cast<size_t>(count) * 3);
    std::vector<float> angularValues(static_cast<size_t>(count) * 3);
    std::memcpy(linearValues.data(), values[0].data(), static_cast<size_t>(byteSize));
    std::memcpy(angularValues.data(), values[1].data(), static_cast<size_t>(byteSize));
    ApplyRigidbodyImpulseValues(bodies, linearValues.data(), angularValues.data());
}

void RequirePositive(float value, const char *name)
{
    if (!std::isfinite(value) || value <= 0.0f)
        throw std::invalid_argument(std::string(name) + " must be finite and greater than zero");
}

void RequirePositiveExtents(const glm::vec3 &value)
{
    RequireFinite(value, "half_extents");
    if (value.x <= 0.0f || value.y <= 0.0f || value.z <= 0.0f)
        throw std::invalid_argument("half_extents must be greater than zero on every axis");
}

void RequireOrientation(const glm::quat &orientation)
{
    if (!std::isfinite(orientation.w) || !std::isfinite(orientation.x) || !std::isfinite(orientation.y) ||
        !std::isfinite(orientation.z) || glm::dot(orientation, orientation) <= 1e-12f)
        throw std::invalid_argument("orientation must be a finite, non-zero quaternion");
}

py::list BorrowedColliderList(const std::vector<Collider *> &colliders)
{
    py::list result;
    for (Collider *collider : colliders) {
        if (collider)
            result.append(py::cast(collider, py::return_value_policy::reference));
    }
    return result;
}
} // namespace

void RegisterPhysicsBindings(py::module_ &m)
{
    using namespace pybind11::literals;

    // ====================================================================
    // CollisionInfo struct (Unity: Collision)
    // ====================================================================
    const auto attachedBody = [](const PhysicsTargetReference &target) -> Rigidbody * {
        auto *collider = target.GetCollider();
        return collider ? collider->GetAttachedRigidbody() : nullptr;
    };
    const auto hitTransform = [attachedBody](const PhysicsTargetReference &target) -> Transform * {
        if (auto *body = attachedBody(target))
            return body->GetGameObject()->GetTransform();
        auto *object = target.GetGameObject();
        return object ? object->GetTransform() : nullptr;
    };
    const auto collisionTransform = [](const CollisionInfo &value) -> Transform * {
        if (auto *body = dynamic_cast<Rigidbody *>(value.bodyTarget.GetComponent()))
            return body->GetGameObject()->GetTransform();
        auto *object = value.target.GetGameObject();
        return object ? object->GetTransform() : nullptr;
    };
    py::class_<CollisionInfo>(m, "CollisionInfo")
        .def(py::init<>())
        .def_property_readonly(
            "rigidbody",
            [](const CollisionInfo &value) { return dynamic_cast<Rigidbody *>(value.bodyTarget.GetComponent()); },
            py::return_value_policy::reference)
        .def_property_readonly(
            "transform", [collisionTransform](const CollisionInfo &value) { return collisionTransform(value); },
            py::return_value_policy::reference)
        .def_property_readonly(
            "collider", [](const CollisionInfo &c) { return c.target.GetCollider(); },
            py::return_value_policy::reference, "The other Collider involved in the collision")
        .def_property_readonly(
            "collider_id",
            [](const CollisionInfo &c) {
                const auto *collider = c.target.GetCollider();
                return collider ? collider->GetComponentID() : uint64_t{0};
            },
            "Other Collider component ID, or zero if it no longer exists")
        .def_property_readonly(
            "game_object",
            [collisionTransform](const CollisionInfo &c) {
                auto *transform = collisionTransform(c);
                return transform ? transform->GetGameObject() : nullptr;
            },
            py::return_value_policy::reference, "The other GameObject involved in the collision")
        .def_property_readonly(
            "contact_point", [](const CollisionInfo &c) { return c.contactPoint; }, "World-space contact point")
        .def_property_readonly(
            "contact_normal", [](const CollisionInfo &c) { return c.contactNormal; },
            "Contact normal (points from other towards this)")
        .def_property_readonly(
            "relative_velocity", [](const CollisionInfo &c) { return c.relativeVelocity; },
            "Relative velocity between the two bodies")
        .def("__repr__", [](const CollisionInfo &c) {
            GameObject *owner = c.target.GetGameObject();
            std::string goName = owner ? owner->GetName() : "null";
            return "<CollisionInfo other='" + goName + "'>";
        });

    // ====================================================================
    // RaycastHit struct
    // ====================================================================
    py::class_<PhysicsPenetrationResult>(m, "PenetrationResult")
        .def_readonly("direction", &PhysicsPenetrationResult::direction,
                      "World-space unit direction to push A out of B")
        .def_readonly("distance", &PhysicsPenetrationResult::distance, "Positive penetration depth in meters")
        .def_readonly("point_a", &PhysicsPenetrationResult::pointA, "World-space point on A")
        .def_readonly("point_b", &PhysicsPenetrationResult::pointB, "World-space point on B");

    py::class_<RaycastHit>(m, "RaycastHit")
        .def(py::init<>())
        .def_property_readonly(
            "rigidbody", [attachedBody](const RaycastHit &value) { return attachedBody(value.target); },
            py::return_value_policy::reference)
        .def_property_readonly(
            "transform", [hitTransform](const RaycastHit &value) { return hitTransform(value.target); },
            py::return_value_policy::reference)
        .def_property_readonly(
            "point", [](const RaycastHit &h) { return h.point; }, "World-space hit point")
        .def_property_readonly(
            "normal", [](const RaycastHit &h) { return h.normal; }, "Surface normal at hit point")
        .def_property_readonly(
            "distance", [](const RaycastHit &h) { return h.distance; }, "Distance from ray origin to hit")
        .def_property_readonly(
            "body_id", [](const RaycastHit &h) { return h.bodyId; }, "Native physics body identity")
        .def_property_readonly(
            "sub_shape_id", [](const RaycastHit &h) { return h.subShapeId; }, "Sub-shape identity inside the body")
        .def_property_readonly(
            "triangle_index",
            [](const RaycastHit &h) -> py::object {
                return h.triangleIndex == 0xFFFFFFFF ? py::none() : py::cast(h.triangleIndex);
            },
            "Cooked triangle index for a non-convex MeshCollider hit, otherwise None")
        .def_property_readonly(
            "game_object", [](const RaycastHit &h) { return h.target.GetGameObject(); },
            py::return_value_policy::reference, "Hit GameObject")
        .def_property_readonly(
            "collider", [](const RaycastHit &h) { return h.target.GetCollider(); }, py::return_value_policy::reference,
            "Hit Collider component")
        .def("__repr__", [](const RaycastHit &h) { return "<RaycastHit dist=" + std::to_string(h.distance) + ">"; });

    // ====================================================================
    py::enum_<PhysicsMaterialCombine>(m, "PhysicsMaterialCombine")
        .value("Average", PhysicsMaterialCombine::Average)
        .value("Minimum", PhysicsMaterialCombine::Minimum)
        .value("Multiply", PhysicsMaterialCombine::Multiply)
        .value("Maximum", PhysicsMaterialCombine::Maximum);

    // Collider base (abstract — not directly constructible)
    // ====================================================================
    NativeClass<Collider, Component>(m, "Collider")
        .def_property_readonly("attached_rigidbody", &Collider::GetAttachedRigidbody,
                               py::return_value_policy::reference,
                               "The Rigidbody on this object or its nearest ancestor")
        .def_property("is_trigger", &Collider::IsTrigger, &Collider::SetIsTrigger, "Is this collider a trigger volume?")
        .def_property(
            "center", [](Collider *c) { return c->GetCenter(); },
            [](Collider *c, const glm::vec3 &v) { c->SetCenter(v); }, "Center offset in local space")
        .def_property(
            "physic_material", &Collider::GetPhysicMaterial,
            [](Collider &c, std::shared_ptr<PhysicMaterial> material) { c.SetPhysicMaterial(std::move(material)); },
            "Shared PhysicMaterial; None uses engine defaults")
        .def_property(
            "material", &Collider::GetMaterial,
            [](Collider &c, std::shared_ptr<PhysicMaterial> material) { c.SetPhysicMaterial(std::move(material)); },
            "Private surface instance; first read detaches from the shared material")
        .def_property_readonly("_material_is_instance", &Collider::IsMaterialInstance)
        .def("_set_physic_material_binding", &Collider::SetPhysicMaterial, "material"_a, "instance"_a)
        .def_property("physic_material_guid", &Collider::GetPhysicMaterialGuid, &Collider::SetPhysicMaterialGuid,
                      "GUID of the persistent PhysicMaterial asset")
        .def(
            "raycast",
            [](const Collider &collider, const glm::vec3 &origin, const glm::vec3 &direction,
               float maxDistance) -> py::object {
                RequireFinite(origin, "origin");
                RequireDirectionAndDistance(direction, maxDistance);
                RaycastHit hit;
                if (PhysicsWorld::Instance().RaycastCollider(collider, origin, direction, maxDistance, hit))
                    return py::cast(hit);
                return py::none();
            },
            "origin"_a, "direction"_a, "max_distance"_a = 1000.0f,
            "Cast a ray against this collider only; layer and trigger filters do not apply")
        .def(
            "closest_point",
            [](const Collider &collider, const glm::vec3 &point) {
                RequireFinite(point, "point");
                return PhysicsWorld::Instance().ClosestPointOnCollider(collider, point);
            },
            "point"_a,
            "Return the closest world-space point on this collider. Convex colliders preserve interior "
            "points. Non-convex meshes use triangle surfaces.")
        .def("serialize", &Collider::Serialize)
        .def("deserialize", &Collider::Deserialize, "json_str"_a);

    // ====================================================================
    // BoxCollider
    // ====================================================================
    NativeClass<BoxCollider, Collider>(m, "BoxCollider")
        .def(py::init<>())
        .def_property(
            "size", [](BoxCollider *c) { return c->GetSize(); },
            [](BoxCollider *c, const glm::vec3 &v) { c->SetSize(v); }, "Size of the box collider (full extents)")
        .def("serialize", &BoxCollider::Serialize)
        .def("deserialize", &BoxCollider::Deserialize, "json_str"_a);

    // ====================================================================
    // SphereCollider
    // ====================================================================
    NativeClass<SphereCollider, Collider>(m, "SphereCollider")
        .def(py::init<>())
        .def_property("radius", &SphereCollider::GetRadius, &SphereCollider::SetRadius, "Radius of the sphere collider")
        .def("serialize", &SphereCollider::Serialize)
        .def("deserialize", &SphereCollider::Deserialize, "json_str"_a);

    // ====================================================================
    // CapsuleCollider
    // ====================================================================
    NativeClass<CapsuleCollider, Collider>(m, "CapsuleCollider")
        .def(py::init<>())
        .def_property("radius", &CapsuleCollider::GetRadius, &CapsuleCollider::SetRadius,
                      "Radius of the capsule collider")
        .def_property("height", &CapsuleCollider::GetHeight, &CapsuleCollider::SetHeight,
                      "Total height of the capsule (including caps)")
        .def_property("direction", &CapsuleCollider::GetDirection, &CapsuleCollider::SetDirection,
                      "Direction axis: 0=X, 1=Y, 2=Z")
        .def("serialize", &CapsuleCollider::Serialize)
        .def("deserialize", &CapsuleCollider::Deserialize, "json_str"_a);

    // ====================================================================
    // CylinderCollider
    // ====================================================================
    NativeClass<CylinderCollider, Collider>(m, "CylinderCollider")
        .def(py::init<>())
        .def_property("radius", &CylinderCollider::GetRadius, &CylinderCollider::SetRadius,
                      "Radius of the cylinder collider")
        .def_property("height", &CylinderCollider::GetHeight, &CylinderCollider::SetHeight,
                      "Total height of the cylinder")
        .def_property("direction", &CylinderCollider::GetDirection, &CylinderCollider::SetDirection,
                      "Direction axis: 0=X, 1=Y, 2=Z")
        .def("serialize", &CylinderCollider::Serialize)
        .def("deserialize", &CylinderCollider::Deserialize, "json_str"_a);

    // ====================================================================
    // HeightfieldCollider
    // ====================================================================
    NativeClass<HeightfieldCollider, Collider>(m, "HeightfieldCollider")
        .def(py::init<>())
        .def_property("size", &HeightfieldCollider::GetSize, &HeightfieldCollider::SetSize,
                      "Full X/Z footprint and Y height scale")
        .def_property_readonly("sample_count", &HeightfieldCollider::GetSampleCount)
        .def_property("heights", &HeightfieldCollider::GetHeights, &HeightfieldCollider::SetHeightSamples,
                      "Normalized row-major elevations; assigning a complete square grid sets sample_count")
        .def("set_heights", &HeightfieldCollider::SetHeights, "heights"_a, "sample_count"_a,
             "Replace an even square grid of at least four samples per side")
        .def("serialize", &HeightfieldCollider::Serialize)
        .def("deserialize", &HeightfieldCollider::Deserialize, "json_str"_a);

    // ====================================================================
    // MeshCollider
    // ====================================================================
    NativeClass<MeshCollider, Collider>(m, "MeshCollider")
        .def(py::init<>())
        .def("recook", &MeshCollider::OnMeshGeometryChanged,
             "Request collision rebuilding from current sibling MeshRenderer geometry")
        .def_property("convex", &MeshCollider::IsConvex, &MeshCollider::SetConvex,
                      "Use convex hull collision. Dynamic rigidbodies set this property to true.")
        .def_property_readonly("shape_error", &MeshCollider::GetShapeError,
                               "Last mesh cooking error; empty after successful shape creation")
        .def_property_readonly("is_cooking", &MeshCollider::IsCooking,
                               "Whether immutable collision geometry is currently cooking on a worker")
        .def_property_readonly(
            "collision_geometry_revision", &MeshCollider::GetCollisionGeometryRevision,
            "Monotonic revision of collision geometry that has been atomically published to the physics world")
        .def_static("clear_cooking_cache", &MeshCollider::ClearCookingCache,
                    "Clear cached CPU mesh-cooking payloads and reset hit/miss counters")
        .def_static(
            "get_cooking_cache_stats",
            []() {
                const auto [hits, misses] = MeshCollider::GetCookingCacheStats();
                py::dict stats;
                stats["hits"] = hits;
                stats["misses"] = misses;
                stats["pending"] = MeshCollider::GetPendingCookingCount();
                stats["async_submissions"] = MeshCollider::GetAsyncCookingSubmissionCount();
                return stats;
            },
            "Return CPU mesh-cooking cache and worker counters")
        .def(
            "get_convex_hull_positions",
            [](const MeshCollider &mc) -> py::list {
                py::list result;
                for (const auto &v : mc.GetConvexHullPositions()) {
                    result.append(py::make_tuple(v.x, v.y, v.z));
                }
                return result;
            },
            "Convex hull vertex positions in local space")
        .def(
            "get_convex_hull_edges",
            [](const MeshCollider &mc) -> py::list {
                py::list result;
                for (auto idx : mc.GetConvexHullEdges()) {
                    result.append(idx);
                }
                return result;
            },
            "Convex hull edge index pairs [a0,b0, a1,b1, ...]")
        .def("serialize", &MeshCollider::Serialize)
        .def("deserialize", &MeshCollider::Deserialize, "json_str"_a);

    // ====================================================================
    // ForceMode enum (Unity: ForceMode)
    // ====================================================================
    py::enum_<ForceMode>(m, "ForceMode")
        .value("Force", ForceMode::Force, "Continuous force (mass-dependent)")
        .value("Acceleration", ForceMode::Acceleration, "Continuous acceleration (mass-independent)")
        .value("Impulse", ForceMode::Impulse, "Instant force impulse (mass-dependent)")
        .value("VelocityChange", ForceMode::VelocityChange, "Instant velocity change (mass-independent)")
        .export_values();

    // ====================================================================
    // RigidbodyConstraints enum (Unity: RigidbodyConstraints)
    // ====================================================================
    py::enum_<RigidbodyConstraints>(m, "RigidbodyConstraints")
        .value("None", RigidbodyConstraints::None, "No constraints")
        .value("FreezePositionX", RigidbodyConstraints::FreezePositionX)
        .value("FreezePositionY", RigidbodyConstraints::FreezePositionY)
        .value("FreezePositionZ", RigidbodyConstraints::FreezePositionZ)
        .value("FreezeRotationX", RigidbodyConstraints::FreezeRotationX)
        .value("FreezeRotationY", RigidbodyConstraints::FreezeRotationY)
        .value("FreezeRotationZ", RigidbodyConstraints::FreezeRotationZ)
        .value("FreezePosition", RigidbodyConstraints::FreezePosition, "Freeze all position axes")
        .value("FreezeRotation", RigidbodyConstraints::FreezeRotation, "Freeze all rotation axes")
        .value("FreezeAll", RigidbodyConstraints::FreezeAll, "Freeze all position and rotation axes")
        .export_values();

    // ====================================================================
    // CollisionDetectionMode enum (Unity: CollisionDetectionMode)
    // ====================================================================
    py::enum_<CollisionDetectionMode>(m, "CollisionDetectionMode")
        .value("Discrete", CollisionDetectionMode::Discrete)
        .value("Continuous", CollisionDetectionMode::Continuous)
        .value("ContinuousDynamic", CollisionDetectionMode::ContinuousDynamic)
        .export_values();

    py::enum_<RigidbodyInterpolation>(m, "RigidbodyInterpolation")
        .value("None", RigidbodyInterpolation::None)
        .value("Interpolate", RigidbodyInterpolation::Interpolate)
        .export_values();

    // ====================================================================
    // Rigidbody component (Unity: Rigidbody)
    // ====================================================================
    NativeClass<PhysicsBody, Component>(m, "PhysicsBody");

    NativeClass<Rigidbody, PhysicsBody>(m, "Rigidbody")
        .def(py::init<>())
        // ---- Serialized properties ----
        .def_property("mass", &Rigidbody::GetMass, &Rigidbody::SetMass, "Mass in kilograms (default 1)")
        .def("set_mass_properties", &Rigidbody::SetMassProperties, "mass"_a, "center"_a, "moments"_a,
             "rotation"_a = glm::quat(1.0f, 0.0f, 0.0f, 0.0f),
             "Set local COM and principal inertia at unit object scale; geometry stays fixed.")
        .def("reset_mass_properties", &Rigidbody::ResetMassProperties,
             "Return to geometry-derived center of mass and inertia, retaining total mass.")
        .def_property_readonly(
            "mass_properties",
            [](const Rigidbody &body) -> py::object {
                const auto &properties = body.GetAuthoredMassProperties();
                if (!properties)
                    return py::none();
                return py::dict("center"_a = properties->center, "moments"_a = properties->moments,
                                "rotation"_a = properties->rotation);
            },
            "Explicit unit-scale mass properties, or None for geometry-derived properties.")
        .def_property_readonly("inertia_tensor", &Rigidbody::GetInertiaTensor,
                               "Accepted computed principal moments; rotation locks use world axes independently.")
        .def_property_readonly(
            "inertia_tensor_rotation", &Rigidbody::GetInertiaTensorRotation,
            "Accepted computed principal frame relative to the body; available after model acceptance.")
        .def_property("drag", &Rigidbody::GetDrag, &Rigidbody::SetDrag, "Linear drag (default 0)")
        .def_property("linear_damping", &Rigidbody::GetDrag, &Rigidbody::SetDrag,
                      "Linear damping (Unity 6.7 alias for drag, default 0)")
        .def_property("angular_drag", &Rigidbody::GetAngularDrag, &Rigidbody::SetAngularDrag,
                      "Angular drag (default 0.05)")
        .def_property("angular_damping", &Rigidbody::GetAngularDrag, &Rigidbody::SetAngularDrag,
                      "Angular damping (Unity 6.7 alias for angular_drag, default 0.05)")
        .def_property("use_gravity", &Rigidbody::GetUseGravity, &Rigidbody::SetUseGravity,
                      "Use gravity? (default true)")
        .def_property("is_kinematic", &Rigidbody::IsKinematic, &Rigidbody::SetIsKinematic,
                      "Is kinematic? (default false)")
        .def_property("constraints", &Rigidbody::GetConstraints, &Rigidbody::SetConstraints,
                      "Constraints bitmask (RigidbodyConstraints)")
        .def_property("freeze_rotation", &Rigidbody::GetFreezeRotation, &Rigidbody::SetFreezeRotation,
                      "Shortcut to freeze all rotation axes")
        .def_property(
            "freeze_position_x", [](Rigidbody *rb) { return (static_cast<int>(rb->GetConstraints()) & 2) != 0; },
            [](Rigidbody *rb, bool v) {
                int c = static_cast<int>(rb->GetConstraints());
                rb->SetConstraints(v ? (c | 2) : (c & ~2));
            },
            "Freeze position X axis")
        .def_property(
            "freeze_position_y", [](Rigidbody *rb) { return (static_cast<int>(rb->GetConstraints()) & 4) != 0; },
            [](Rigidbody *rb, bool v) {
                int c = static_cast<int>(rb->GetConstraints());
                rb->SetConstraints(v ? (c | 4) : (c & ~4));
            },
            "Freeze position Y axis")
        .def_property(
            "freeze_position_z", [](Rigidbody *rb) { return (static_cast<int>(rb->GetConstraints()) & 8) != 0; },
            [](Rigidbody *rb, bool v) {
                int c = static_cast<int>(rb->GetConstraints());
                rb->SetConstraints(v ? (c | 8) : (c & ~8));
            },
            "Freeze position Z axis")
        .def_property(
            "freeze_rotation_x", [](Rigidbody *rb) { return (static_cast<int>(rb->GetConstraints()) & 16) != 0; },
            [](Rigidbody *rb, bool v) {
                int c = static_cast<int>(rb->GetConstraints());
                rb->SetConstraints(v ? (c | 16) : (c & ~16));
            },
            "Freeze rotation X axis")
        .def_property(
            "freeze_rotation_y", [](Rigidbody *rb) { return (static_cast<int>(rb->GetConstraints()) & 32) != 0; },
            [](Rigidbody *rb, bool v) {
                int c = static_cast<int>(rb->GetConstraints());
                rb->SetConstraints(v ? (c | 32) : (c & ~32));
            },
            "Freeze rotation Y axis")
        .def_property(
            "freeze_rotation_z", [](Rigidbody *rb) { return (static_cast<int>(rb->GetConstraints()) & 64) != 0; },
            [](Rigidbody *rb, bool v) {
                int c = static_cast<int>(rb->GetConstraints());
                rb->SetConstraints(v ? (c | 64) : (c & ~64));
            },
            "Freeze rotation Z axis")
        .def_property("collision_detection_mode", &Rigidbody::GetCollisionDetectionMode,
                      &Rigidbody::SetCollisionDetectionMode,
                      "Collision detection mode. Dynamic Continuous uses Jolt LinearCast sweep CCD.")
        .def_property("interpolation", &Rigidbody::GetInterpolation, &Rigidbody::SetInterpolation,
                      "Presentation interpolation mode (0=None, 1=Interpolate)")
        .def_property("max_angular_velocity", &Rigidbody::GetMaxAngularVelocity, &Rigidbody::SetMaxAngularVelocity,
                      "Maximum angular velocity in rad/s (default 7)")
        .def_property("max_linear_velocity", &Rigidbody::GetMaxLinearVelocity, &Rigidbody::SetMaxLinearVelocity,
                      "Maximum linear velocity in m/s")
        // ---- Velocity ----
        .def_property(
            "velocity", [](Rigidbody *rb) { return rb->GetVelocity(); },
            [](Rigidbody *rb, const glm::vec3 &v) { rb->SetVelocity(v); }, "Linear velocity in world space")
        .def_property(
            "linear_velocity", [](Rigidbody *rb) { return rb->GetVelocity(); },
            [](Rigidbody *rb, const glm::vec3 &v) { rb->SetVelocity(v); },
            "Linear velocity in world space (Unity 6.7 alias for velocity)")
        .def_property(
            "angular_velocity", [](Rigidbody *rb) { return rb->GetAngularVelocity(); },
            [](Rigidbody *rb, const glm::vec3 &v) { rb->SetAngularVelocity(v); }, "Angular velocity in world space")
        // ---- Read-only world info ----
        .def(
            "get_point_velocity",
            [](const Rigidbody &body, const glm::vec3 &point) {
                RequireFinite(point, "point");
                return body.GetVelocity() + glm::cross(body.GetAngularVelocity(), point - body.GetWorldCenterOfMass());
            },
            "point"_a, "World-space velocity at a point, including rotation about the physical center of mass")
        .def("get_point_velocities", &GetPointVelocities, py::arg("points").noconvert(), py::arg("output").noconvert(),
             "Write world-space point velocities into caller-owned float32 (N, 3) output")
        .def_property_readonly(
            "world_center_of_mass", [](Rigidbody *rb) { return rb->GetWorldCenterOfMass(); },
            "World-space center of mass (read-only)")
        .def_property("position", &Rigidbody::GetPosition, &Rigidbody::SetPosition,
                      "World-space position. Assignment teleports while preserving velocity.")
        .def_property("rotation", &Rigidbody::GetRotation, &Rigidbody::SetRotation,
                      "World-space rotation. Assignment teleports while preserving velocity.")
        // ---- Force / Torque ----
        .def(
            "add_force", [](Rigidbody *rb, const glm::vec3 &f, ForceMode mode) { rb->AddForce(f, mode); }, "force"_a,
            "mode"_a = ForceMode::Force, "Add a force to the rigidbody")
        .def(
            "add_torque", [](Rigidbody *rb, const glm::vec3 &t, ForceMode mode) { rb->AddTorque(t, mode); }, "torque"_a,
            "mode"_a = ForceMode::Force, "Add a torque to the rigidbody")
        .def(
            "add_force_at_position",
            [](Rigidbody *rb, const glm::vec3 &f, const glm::vec3 &p, ForceMode mode) {
                rb->AddForceAtPosition(f, p, mode);
            },
            "force"_a, "position"_a, "mode"_a = ForceMode::Force, "Add a force at a world-space position")
        // ---- Kinematic movement ----
        .def(
            "move_position", [](Rigidbody *rb, const glm::vec3 &p) { rb->MovePosition(p); }, "position"_a,
            "Move kinematic body to target position")
        .def(
            "move_rotation", [](Rigidbody *rb, const glm::quat &q) { rb->MoveRotation(q); }, "rotation"_a,
            "Rotate kinematic body to target rotation")
        // ---- Sleep ----
        .def("is_sleeping", &Rigidbody::IsSleeping, "Is the rigidbody sleeping?")
        .def("wake_up", &Rigidbody::WakeUp, "Wake the rigidbody up")
        .def("sleep", &Rigidbody::Sleep, "Put the rigidbody to sleep")
        .def("serialize", &Rigidbody::Serialize)
        .def("deserialize", &Rigidbody::Deserialize, "json_str"_a);

    py::enum_<ArticulationJointType>(m, "ArticulationJointType")
        .value("Fixed", ArticulationJointType::Fixed)
        .value("Revolute", ArticulationJointType::Revolute)
        .value("Prismatic", ArticulationJointType::Prismatic)
        .value("Spherical", ArticulationJointType::Spherical)
        .export_values();

    NativeClass<ArticulationBody, Rigidbody>(m, "ArticulationBody")
        .def(py::init<>())
        .def_property(
            "joint_type", [](const ArticulationBody &ab) { return static_cast<int>(ab.GetJointType()); },
            [](ArticulationBody &ab, int v) { ab.SetJointType(static_cast<ArticulationJointType>(v)); })
        .def_property("immovable", &ArticulationBody::IsImmovable, &ArticulationBody::SetImmovable)
        .def_property("anchor_position", &ArticulationBody::GetAnchorPosition, &ArticulationBody::SetAnchorPosition)
        .def_property("joint_axis", &ArticulationBody::GetJointAxis, &ArticulationBody::SetJointAxis)
        .def_property("stiffness", &ArticulationBody::GetStiffness, &ArticulationBody::SetStiffness)
        .def_property("damping", &ArticulationBody::GetDamping, &ArticulationBody::SetDamping)
        .def_property("target_position", &ArticulationBody::GetTargetPosition, &ArticulationBody::SetTargetPosition)
        .def_property("armature", &ArticulationBody::GetArmature, &ArticulationBody::SetArmature)
        .def_property("use_limits", &ArticulationBody::GetUseLimits, &ArticulationBody::SetUseLimits)
        .def_property("lower_limit", &ArticulationBody::GetLowerLimit, &ArticulationBody::SetLowerLimit)
        .def_property("upper_limit", &ArticulationBody::GetUpperLimit, &ArticulationBody::SetUpperLimit)
        .def_property_readonly("is_root", &ArticulationBody::IsArticulationRoot)
        .def_property_readonly("dof_count", &ArticulationBody::GetDofCount);

    NativeClass<Joint, Component>(m, "Joint")
        .def_property("anchor", &Joint::GetAnchor, &Joint::SetAnchor)
        .def_property("connected_body", &Joint::GetConnectedBody, &Joint::SetConnectedBody,
                      py::return_value_policy::reference)
        .def_property("enable_collision", &Joint::GetEnableCollision, &Joint::SetEnableCollision)
        .def_property("break_force", &Joint::GetBreakForce, &Joint::SetBreakForce,
                      "Break force in N; zero disables it.")
        .def_property("break_torque", &Joint::GetBreakTorque, &Joint::SetBreakTorque,
                      "Break torque in N m; zero disables it.")
        .def_property("report_reaction", &Joint::GetReportReaction, &Joint::SetReportReaction,
                      "Record solved reactions even when both break thresholds are disabled.")
        .def_property_readonly("is_broken", &Joint::QueryIsBroken)
        .def_property_readonly("reaction_force", &Joint::GetReactionForce,
                               "Peak signed world-space force on the owner at the joint anchor, in N.")
        .def_property_readonly("reaction_torque", &Joint::GetReactionTorque,
                               "Peak signed world-space couple on the owner, in N m.")
        .def("_read_inspector_motion",
             [](const Joint &joint) { return PhysicsWorld::Instance().ReadJointInspectorMotion(joint); });

    py::enum_<JointMotorMode>(m, "JointMotorMode")
        .value("Off", JointMotorMode::Off)
        .value("Velocity", JointMotorMode::Velocity)
        .value("Position", JointMotorMode::Position)
        .value("PositionAndVelocity", JointMotorMode::PositionAndVelocity);
    py::enum_<JointSwingType>(m, "JointSwingType")
        .value("Cone", JointSwingType::Cone)
        .value("Pyramid", JointSwingType::Pyramid);
    py::enum_<JointMotion>(m, "JointMotion")
        .value("Locked", JointMotion::Locked)
        .value("Limited", JointMotion::Limited)
        .value("Free", JointMotion::Free);
    NativeClass<SixDOFJoint, Joint>(m, "SixDOFJoint")
        .def(py::init<>())
        .def_property("axis", &SixDOFJoint::GetAxis, &SixDOFJoint::SetAxis)
        .def_property("secondary_axis", &SixDOFJoint::GetSecondaryAxis, &SixDOFJoint::SetSecondaryAxis)
        .def_property("x_motion", &SixDOFJoint::GetXMotion, &SixDOFJoint::SetXMotion)
        .def_property("y_motion", &SixDOFJoint::GetYMotion, &SixDOFJoint::SetYMotion)
        .def_property("z_motion", &SixDOFJoint::GetZMotion, &SixDOFJoint::SetZMotion)
        .def_property("angular_x_motion", &SixDOFJoint::GetAngularXMotion, &SixDOFJoint::SetAngularXMotion)
        .def_property("angular_y_motion", &SixDOFJoint::GetAngularYMotion, &SixDOFJoint::SetAngularYMotion)
        .def_property("angular_z_motion", &SixDOFJoint::GetAngularZMotion, &SixDOFJoint::SetAngularZMotion)
        .def_property("linear_limit_minimum", &SixDOFJoint::GetLinearLimitMinimum, &SixDOFJoint::SetLinearLimitMinimum)
        .def_property("linear_limit_maximum", &SixDOFJoint::GetLinearLimitMaximum, &SixDOFJoint::SetLinearLimitMaximum)
        .def_property("angular_limit_minimum", &SixDOFJoint::GetAngularLimitMinimum,
                      &SixDOFJoint::SetAngularLimitMinimum)
        .def_property("angular_limit_maximum", &SixDOFJoint::GetAngularLimitMaximum,
                      &SixDOFJoint::SetAngularLimitMaximum)
        .def_property("linear_limit_stiffness", &SixDOFJoint::GetLinearLimitStiffness,
                      &SixDOFJoint::SetLinearLimitStiffness)
        .def_property("linear_limit_damping", &SixDOFJoint::GetLinearLimitDamping, &SixDOFJoint::SetLinearLimitDamping)
        .def_property("linear_friction_force", &SixDOFJoint::GetLinearFrictionForce,
                      &SixDOFJoint::SetLinearFrictionForce)
        .def_property("angular_friction_torque", &SixDOFJoint::GetAngularFrictionTorque,
                      &SixDOFJoint::SetAngularFrictionTorque)
        .def_property("linear_motor_stiffness", &SixDOFJoint::GetLinearMotorStiffness,
                      &SixDOFJoint::SetLinearMotorStiffness)
        .def_property("linear_motor_damping", &SixDOFJoint::GetLinearMotorDamping, &SixDOFJoint::SetLinearMotorDamping)
        .def_property("linear_motor_max_force", &SixDOFJoint::GetLinearMotorMaxForce,
                      &SixDOFJoint::SetLinearMotorMaxForce)
        .def_property("angular_motor_stiffness", &SixDOFJoint::GetAngularMotorStiffness,
                      &SixDOFJoint::SetAngularMotorStiffness)
        .def_property("angular_motor_damping", &SixDOFJoint::GetAngularMotorDamping,
                      &SixDOFJoint::SetAngularMotorDamping)
        .def_property("angular_motor_max_torque", &SixDOFJoint::GetAngularMotorMaxTorque,
                      &SixDOFJoint::SetAngularMotorMaxTorque)
        .def_property("x_motor_mode", &SixDOFJoint::GetXMotorMode, &SixDOFJoint::SetXMotorMode)
        .def_property("y_motor_mode", &SixDOFJoint::GetYMotorMode, &SixDOFJoint::SetYMotorMode)
        .def_property("z_motor_mode", &SixDOFJoint::GetZMotorMode, &SixDOFJoint::SetZMotorMode)
        .def_property("angular_x_motor_mode", &SixDOFJoint::GetAngularXMotorMode, &SixDOFJoint::SetAngularXMotorMode)
        .def_property("angular_y_motor_mode", &SixDOFJoint::GetAngularYMotorMode, &SixDOFJoint::SetAngularYMotorMode)
        .def_property("angular_z_motor_mode", &SixDOFJoint::GetAngularZMotorMode, &SixDOFJoint::SetAngularZMotorMode)
        .def_property("target_position", &SixDOFJoint::GetTargetPosition, &SixDOFJoint::SetTargetPosition)
        .def_property("target_orientation", &SixDOFJoint::GetTargetOrientation, &SixDOFJoint::SetTargetOrientation)
        .def_property("target_velocity", &SixDOFJoint::GetTargetVelocity, &SixDOFJoint::SetTargetVelocity)
        .def_property("target_angular_velocity", &SixDOFJoint::GetTargetAngularVelocity,
                      &SixDOFJoint::SetTargetAngularVelocity)
        .def_property_readonly("current_position", &SixDOFJoint::GetCurrentPosition)
        .def_property_readonly("current_orientation", &SixDOFJoint::GetCurrentOrientation)
        .def("set_frame", &SixDOFJoint::SetFrame, "axis"_a, "secondary_axis"_a)
        .def("set_linear_limits", &SixDOFJoint::SetLinearLimits, "minimum"_a, "maximum"_a)
        .def("set_angular_limits", &SixDOFJoint::SetAngularLimits, "minimum"_a, "maximum"_a);

    NativeClass<SwingTwistJoint, Joint>(m, "SwingTwistJoint")
        .def(py::init<>())
        .def_property("twist_axis", &SwingTwistJoint::GetTwistAxis, &SwingTwistJoint::SetTwistAxis)
        .def_property("plane_axis", &SwingTwistJoint::GetPlaneAxis, &SwingTwistJoint::SetPlaneAxis)
        .def_property("swing_type", &SwingTwistJoint::GetSwingType, &SwingTwistJoint::SetSwingType)
        .def_property("normal_half_cone_angle", &SwingTwistJoint::GetNormalHalfConeAngle,
                      &SwingTwistJoint::SetNormalHalfConeAngle)
        .def_property("plane_half_cone_angle", &SwingTwistJoint::GetPlaneHalfConeAngle,
                      &SwingTwistJoint::SetPlaneHalfConeAngle)
        .def_property("minimum_twist_angle", &SwingTwistJoint::GetMinimumTwistAngle,
                      &SwingTwistJoint::SetMinimumTwistAngle)
        .def_property("maximum_twist_angle", &SwingTwistJoint::GetMaximumTwistAngle,
                      &SwingTwistJoint::SetMaximumTwistAngle)
        .def_property("friction_torque", &SwingTwistJoint::GetFrictionTorque, &SwingTwistJoint::SetFrictionTorque)
        .def_property("swing_motor_mode", &SwingTwistJoint::GetSwingMotorMode, &SwingTwistJoint::SetSwingMotorMode)
        .def_property("twist_motor_mode", &SwingTwistJoint::GetTwistMotorMode, &SwingTwistJoint::SetTwistMotorMode)
        .def_property("swing_motor_stiffness", &SwingTwistJoint::GetSwingMotorStiffness,
                      &SwingTwistJoint::SetSwingMotorStiffness)
        .def_property("swing_motor_damping", &SwingTwistJoint::GetSwingMotorDamping,
                      &SwingTwistJoint::SetSwingMotorDamping)
        .def_property("swing_motor_max_torque", &SwingTwistJoint::GetSwingMotorMaxTorque,
                      &SwingTwistJoint::SetSwingMotorMaxTorque)
        .def_property("twist_motor_stiffness", &SwingTwistJoint::GetTwistMotorStiffness,
                      &SwingTwistJoint::SetTwistMotorStiffness)
        .def_property("twist_motor_damping", &SwingTwistJoint::GetTwistMotorDamping,
                      &SwingTwistJoint::SetTwistMotorDamping)
        .def_property("twist_motor_max_torque", &SwingTwistJoint::GetTwistMotorMaxTorque,
                      &SwingTwistJoint::SetTwistMotorMaxTorque)
        .def_property("target_orientation", &SwingTwistJoint::GetTargetOrientation,
                      &SwingTwistJoint::SetTargetOrientation)
        .def_property("target_angular_velocity", &SwingTwistJoint::GetTargetAngularVelocity,
                      &SwingTwistJoint::SetTargetAngularVelocity)
        .def_property_readonly("current_orientation", &SwingTwistJoint::GetCurrentOrientation)
        .def("set_frame", &SwingTwistJoint::SetFrame, "twist_axis"_a, "plane_axis"_a)
        .def("set_twist_limits", &SwingTwistJoint::SetTwistLimits, "minimum"_a, "maximum"_a);

    NativeClass<DistanceJoint, Joint>(m, "DistanceJoint")
        .def(py::init<>())
        .def_property("connected_anchor", &DistanceJoint::GetConnectedAnchor, &DistanceJoint::SetConnectedAnchor)
        .def_property("auto_distance", &DistanceJoint::GetAutoDistance, &DistanceJoint::SetAutoDistance)
        .def_property("minimum_distance", &DistanceJoint::GetMinimumDistance, &DistanceJoint::SetMinimumDistance)
        .def_property("maximum_distance", &DistanceJoint::GetMaximumDistance, &DistanceJoint::SetMaximumDistance)
        .def_property("stiffness", &DistanceJoint::GetStiffness, &DistanceJoint::SetStiffness)
        .def_property("damping", &DistanceJoint::GetDamping, &DistanceJoint::SetDamping)
        .def_property_readonly("current_distance", &DistanceJoint::GetCurrentDistance)
        .def("set_limits", &DistanceJoint::SetLimits, "minimum"_a, "maximum"_a);

    NativeClass<Ragdoll, Component>(m, "Ragdoll")
        .def(py::init<>())
        .def_property("active", &Ragdoll::GetActive, &Ragdoll::SetActive)
        .def_property("drive_animation", &Ragdoll::GetDriveAnimation, &Ragdoll::SetDriveAnimation)
        .def("set_passive", &Ragdoll::SetPassive)
        .def_property_readonly("is_bound", &Ragdoll::IsBound)
        .def_property_readonly("bodies", &Ragdoll::GetBodies)
        .def_property_readonly("body_count", &Ragdoll::GetBodyCount)
        .def_property_readonly("constraint_count", &Ragdoll::GetConstraintCount)
        .def_property_readonly("skeleton", &Ragdoll::GetSkeleton, py::return_value_policy::reference)
        .def_property("total_mass", &Ragdoll::GetTotalMass, &Ragdoll::SetTotalMass)
        .def("generate_physics", [](Ragdoll &self) { return self.GeneratePhysics(); })
        .def("rebuild", &Ragdoll::Rebuild)
        .def("drive_pose", &Ragdoll::DrivePose, py::arg("world_rotations"));

    NativeClass<FixedJoint, Joint>(m, "FixedJoint").def(py::init<>());

    NativeClass<HingeJoint, Joint>(m, "HingeJoint")
        .def(py::init<>())
        .def_property("axis", &HingeJoint::GetAxis, &HingeJoint::SetAxis)
        .def_property("use_limits", &HingeJoint::GetUseLimits, &HingeJoint::SetUseLimits)
        .def_property("minimum_angle", &HingeJoint::GetMinimumAngle, &HingeJoint::SetMinimumAngle)
        .def_property("maximum_angle", &HingeJoint::GetMaximumAngle, &HingeJoint::SetMaximumAngle)
        .def_property("motor_enabled", &HingeJoint::GetMotorEnabled, &HingeJoint::SetMotorEnabled)
        .def_property("motor_target_angle", &HingeJoint::GetMotorTargetAngle, &HingeJoint::SetMotorTargetAngle)
        .def_property("motor_stiffness", &HingeJoint::GetMotorStiffness, &HingeJoint::SetMotorStiffness)
        .def_property("motor_damping", &HingeJoint::GetMotorDamping, &HingeJoint::SetMotorDamping)
        .def_property("motor_max_torque", &HingeJoint::GetMotorMaxTorque, &HingeJoint::SetMotorMaxTorque)
        .def_property("joint_damping", &HingeJoint::GetJointDamping, &HingeJoint::SetJointDamping)
        .def_property("friction_torque", &HingeJoint::GetFrictionTorque, &HingeJoint::SetFrictionTorque)
        .def_property("armature", &HingeJoint::GetArmature, &HingeJoint::SetArmature)
        .def_property_readonly("current_angle", &HingeJoint::GetCurrentAngle)
        .def_property_readonly("current_angular_velocity", &HingeJoint::GetCurrentAngularVelocity)
        .def("serialize", &HingeJoint::Serialize)
        .def("deserialize", &HingeJoint::Deserialize, "json_str"_a);

    NativeClass<SliderJoint, Joint>(m, "SliderJoint")
        .def(py::init<>())
        .def_property("axis", &SliderJoint::GetAxis, &SliderJoint::SetAxis)
        .def_property("use_limits", &SliderJoint::GetUseLimits, &SliderJoint::SetUseLimits)
        .def_property("minimum_distance", &SliderJoint::GetMinimumDistance, &SliderJoint::SetMinimumDistance)
        .def_property("maximum_distance", &SliderJoint::GetMaximumDistance, &SliderJoint::SetMaximumDistance)
        .def_property_readonly("current_position", &SliderJoint::GetCurrentPosition)
        .def("serialize", &SliderJoint::Serialize)
        .def("deserialize", &SliderJoint::Deserialize, "json_str"_a);

    py::class_<HingeJointBatch>(m, "_HingeJointBatch")
        .def(py::init<const std::vector<HingeJoint *> &>(), "joints"_a)
        .def("__len__", &HingeJointBatch::Size)
        .def_property_readonly("world_id", &HingeJointBatch::GetRuntimeWorldId)
        .def_property_readonly("simulation_epoch", &HingeJointBatch::GetSimulationEpoch)
        .def(
            "read_motion",
            [](const HingeJointBatch &batch, py::array output) {
                if (!output.dtype().is(py::dtype::of<float>()) || !(output.flags() & py::array::c_style) ||
                    !output.writeable() || output.ndim() != 2 || output.shape(1) != 2 ||
                    output.shape(0) < static_cast<py::ssize_t>(batch.Size()) ||
                    reinterpret_cast<uintptr_t>(output.data()) % alignof(float))
                    throw py::value_error(
                        "hinge motion requires writable contiguous aligned float32 (capacity,2) storage");
                return batch.ReadMotion(static_cast<float *>(output.mutable_data()), batch.Size() * 2);
            },
            "output"_a)
        .def(
            "set_motor_targets",
            [](const HingeJointBatch &batch, py::array targets, std::optional<uint64_t> expectedStep) {
                const bool layout =
                    (targets.ndim() == 1 && targets.shape(0) == static_cast<py::ssize_t>(batch.Size())) ||
                    (targets.ndim() == 2 && targets.shape(0) == static_cast<py::ssize_t>(batch.Size()) &&
                     targets.shape(1) == 1);
                if (!targets.dtype().is(py::dtype::of<float>()) || !(targets.flags() & py::array::c_style) || !layout ||
                    reinterpret_cast<uintptr_t>(targets.data()) % alignof(float))
                    throw py::value_error("hinge targets require contiguous aligned float32 (N,) or (N,1) storage");
                batch.SetMotorTargets(static_cast<const float *>(targets.data()), batch.Size(), expectedStep);
            },
            "targets"_a, py::kw_only(), "expected_step"_a = py::none());

    // ====================================================================
    // Physics static class (Unity: Physics.Raycast)
    // ====================================================================
    py::class_<PhysicsParticipantOutput, std::shared_ptr<PhysicsParticipantOutput>>(m, "_PhysicsParticipantOutput")
        .def_property_readonly("done", &PhysicsParticipantOutput::IsDone)
        .def_property_readonly("ready", &PhysicsParticipantOutput::IsReady)
        .def_property_readonly("error", &PhysicsParticipantOutput::Error)
        .def_property_readonly("device",
                               [](const PhysicsParticipantOutput &value) { return value.cpu ? "cpu" : "gpu"; })
        .def_property_readonly(
            "shape", [](const PhysicsParticipantOutput &value) { return py::make_tuple(value.layout.elementCount); })
        .def_property_readonly("dtype",
                               [](const PhysicsParticipantOutput &value) {
                                   switch (value.layout.scalarType) {
                                   case rhi::ComputeScalarType::Float32:
                                       return "float32";
                                   case rhi::ComputeScalarType::Int32:
                                       return "int32";
                                   case rhi::ComputeScalarType::UInt32:
                                       return "uint32";
                                   case rhi::ComputeScalarType::Int64:
                                       return "int64";
                                   }
                                   throw std::logic_error("Unknown participant scalar type");
                               })
        .def_property_readonly("storage_byte_size",
                               [](const PhysicsParticipantOutput &value) { return value.layout.GetByteSize(); })
        .def_property_readonly("storage_buffer", [](const PhysicsParticipantOutput &value) { return value.storage; })
        .def_property_readonly("value", [](const PhysicsParticipantOutput &value) { return value.value; })
        .def_property_readonly(
            "cpu_array",
            [](const PhysicsParticipantOutput &value) -> py::object {
                if (!value.cpuValue)
                    return py::none();
                auto owner = std::make_unique<std::shared_ptr<const rhi::TensorBuffer>>(value.cpuValue);
                const auto *data = (*owner)->GetCpuDataPtr();
                const auto dtype = py::dtype(rhi::TensorDTypeName((*owner)->GetDType()));
                py::capsule base(owner.get(), [](void *ptr) {
                    delete static_cast<std::shared_ptr<const rhi::TensorBuffer> *>(ptr);
                });
                owner.release();
                py::array array(dtype, {static_cast<py::ssize_t>(value.layout.elementCount)},
                                {static_cast<py::ssize_t>(value.layout.GetScalarBytes())}, data, base);
                array.attr("setflags")(false);
                return array;
            })
        .def_property_readonly("token",
                               [](const PhysicsParticipantOutput &value) {
                                   return py::make_tuple(value.worldId, value.participantGeneration, value.token);
                               })
        .def_property_readonly(
            "identity",
            [](const PhysicsParticipantOutput &value) -> py::object {
                if (!value.IsReady())
                    return py::none();
                const auto submission = [](rhi::SubmissionTicket ticket) -> py::object {
                    if (!ticket.IsValid())
                        return py::none();
                    return py::make_tuple(ticket.device, static_cast<uint32_t>(ticket.queue), ticket.serial);
                };
                py::dict result;
                result["world_id"] = value.worldId;
                result["component"] =
                    py::make_tuple(value.componentId, value.componentGeneration, value.componentSceneId);
                result["participant_generation"] = value.participantGeneration;
                result["simulation_epoch"] = value.simulationEpoch;
                result["fixed_step_index"] = value.fixedStepIndex;
                result["is_fixed_step"] = value.isFixedStep;
                result["name"] = value.name;
                result["offset"] = value.offset;
                result["count"] = value.layout.elementCount;
                result["source_byte_offset"] = value.sourceByteOffset;
                result["scalar_bytes"] = value.layout.GetScalarBytes();
                result["dtype"] = value.layout.scalarType == rhi::ComputeScalarType::Float32  ? "float32"
                                  : value.layout.scalarType == rhi::ComputeScalarType::Int32  ? "int32"
                                  : value.layout.scalarType == rhi::ComputeScalarType::UInt32 ? "uint32"
                                                                                              : "int64";
                result["shape"] = py::make_tuple(value.layout.elementCount);
                result["lanes"] = value.layout.lanes;
                result["source_write_submission"] = submission(value.sourceWrite);
                result["copy_submission"] = submission(value.copySubmission);
                return std::move(result);
            })
        .def("cancel", &PhysicsParticipantOutput::Cancel)
        .def("fail", &PhysicsParticipantOutput::Fail);
    py::class_<PhysicsParticipant, std::shared_ptr<PhysicsParticipant>>(m, "_PhysicsParticipant")
        .def_property_readonly("ready", &PhysicsParticipant::IsReady)
        .def("close", &PhysicsParticipant::Retire)
        .def("capture_output", &PhysicsParticipant::CaptureOutput, "name"_a, "offset"_a, "count"_a)
        .def("set_count", &PhysicsParticipant::SetCount)
        .def("set_control", [](PhysicsParticipant &owner, const std::string &name, py::bytes value) {
            const std::string bytes = value;
            owner.SetControl(name, std::vector<uint8_t>(bytes.begin(), bytes.end()));
        });

    py::class_<PreparedRigidbodyStateRead>(m, "_RigidbodyStateSelection")
        .def("prepare", &PreparedRigidbodyStateRead::Prepare)
        .def("read", &PreparedRigidbodyStateRead::Read, "output"_a = py::none());

    py::class_<RecordedConstraintWorld>(m, "_RecordedConstraintWorld")
        .def_property_readonly("dofs", [](const RecordedConstraintWorld &record) { return record.tape->dofs; })
        .def_property_readonly("row_capacity",
                               [](const RecordedConstraintWorld &record) { return record.tape->rowCapacity; })
        .def_property_readonly("substep_count",
                               [](const RecordedConstraintWorld &record) { return record.tape->substeps.size(); })
        .def_readonly("fixed_step", &RecordedConstraintWorld::fixedStep)
        .def("prepare_adjoint",
             [](const RecordedConstraintWorld &record, rhi::ComputeHost &host, uint32_t substep,
                const std::shared_ptr<rhi::ComputeBuffer> &seed, uint32_t iterations, float tolerance) {
                 PhysicsWorld::Instance().RequireOwnerThread();
                 auto result = physics::inxphygpu::PrepareConstraintAdjoint(host, *record.tape, record.world, substep,
                                                                            seed, iterations, tolerance);
                 return std::make_tuple(std::move(result.batch), std::move(result.forceGradient),
                                        std::move(result.referenceGradient), std::move(result.diagnostics));
             });

    py::class_<PhysicsWorld, std::unique_ptr<PhysicsWorld, py::nodelete>>(m, "Physics")
        .def_static("_prepare_startup_gpu_programs", [](const std::string &archive) {
            PhysicsWorld::Instance().PrepareStartupGpuPrograms(archive);
        }, py::arg("archive"))
        .def_static("_poll_startup_gpu_programs", [] {
            return PhysicsWorld::Instance().PollStartupGpuPrograms();
        }, py::call_guard<py::gil_scoped_release>())
        .def_static("_prepare_scene_programs", [](Scene *scene) {
            return PhysicsWorld::Instance().PrepareScenePrograms(scene);
        }, py::arg("scene"), py::call_guard<py::gil_scoped_release>())
        .def_static("_record_constraint_tape", [](bool enabled) {
            PhysicsWorld::Instance().SetInxPhyGpuConstraintRecording(enabled);
        })
        .def_static("_latest_constraint_step", &LatestRecordedConstraintWorld)
        .def_static("_get_constraint_tape", []() -> py::object {
            auto record = LatestRecordedConstraintWorld();
            if (!record)
                return py::none();
            const auto &tape = record->tape;
            using physics::inxphygpu::ConstraintTapeBuffer;
            constexpr std::array names{"settings", "counts", "rows", "columns", "row_states",
                                       "contacts", "mass", "mass_topology", "transpose_offsets", "transpose_entries"};
            static_assert(names.size() == static_cast<size_t>(ConstraintTapeBuffer::Count));
            py::list substeps;
            for (const auto &buffers : tape->substeps) {
                py::dict substep;
                for (size_t field = 0; field < buffers.size(); ++field)
                    if (buffers[field])
                        substep[names[field]] = py::cast(buffers[field]);
                substeps.append(std::move(substep));
            }
            py::dict result;
            result["world_row"] = record->world;
            result["fixed_step"] = record->fixedStep;
            result["worlds"] = tape->worlds;
            result["dofs"] = tape->dofs;
            result["row_capacity"] = tape->rowCapacity;
            result["column_capacity"] = tape->columnCapacity;
            result["substeps"] = std::move(substeps);
            return result;
        })
        .def_static("_scene_rigid_step_kernels", [](rhi::ComputeHost &host) {
            return CreateInxPhyGpuAdjointKernels(host, "scene_step_adjoint", "rigid_step_forward", {0, 1, 2, 3, 4, 5, 6},
                                                "rigid_step_backward", {0, 1, 2, 3, 4, 7, 8, 9, 10, 11});
        })
        .def_static("_contact_force_adjoint_kernels", [](rhi::ComputeHost &host, bool coulomb) {
            return CreateInxPhyGpuAdjointKernels(host, "contact_force_adjoint",
                                                coulomb ? "coulomb_force" : "elliptic_force", {0, 1, 2, 3},
                                                coulomb ? "coulomb_force_backward" : "elliptic_force_backward",
                                                {0, 1, 2, 4, 5, 6, 7});
        })
        .def_static("_constraint_adjoint_kernels", [](rhi::ComputeHost &host) {
            auto builder = InxPhyGpuAdjointBuilder(host);
            constexpr auto module = "constraint_adjoint";
            return std::make_tuple(
                builder.Kernel(module, "project_constraint_direction", {0, 1, 2, 3, 4, 5}),
                builder.Kernel(module, "apply_constraint_curvature", {0, 1, 2, 6, 7, 8, 9}),
                builder.Kernel(module, "gather_stationarity_direction", {0, 4, 10, 11, 12, 13, 14, 15}));
        })
        .def_static("_register_participant", [](const Component &component, PhysicsParticipant::Recipes recipes,
                                                const std::map<std::string, std::pair<std::shared_ptr<rhi::ComputeBuffer>, py::bytes>> &controls,
                                                uint32_t count, const std::vector<Rigidbody *> &rigidbodies,
                                                const PhysicsParticipant::ExchangeStates &exchangeStates) {
            PhysicsParticipant::Controls decoded;
            for (const auto &[name, value] : controls) {
                const std::string bytes = value.second;
                decoded.emplace(name, PhysicsParticipantControl{value.first, {bytes.begin(), bytes.end()}});
            }
            return PhysicsWorld::Instance().RegisterParticipant(component, std::move(recipes), std::move(decoded), count,
                                                                 rigidbodies, exchangeStates);
        })
        .def_static("_register_cpu_participant", [](const Component &component, PhysicsParticipant::CpuRecipes recipes,
                                                    const std::map<std::string, std::pair<std::shared_ptr<rhi::TensorBuffer>, py::bytes>> &controls,
                                                    uint32_t count, const std::vector<Rigidbody *> &rigidbodies,
                                                    const PhysicsParticipant::ExchangeStates &exchangeStates) {
            PhysicsParticipant::CpuControls decoded;
            for (const auto &[name, value] : controls) {
                const std::string bytes = value.second;
                decoded.emplace(name, PhysicsParticipantCpuControl{value.first, {bytes.begin(), bytes.end()}});
            }
            return PhysicsWorld::Instance().RegisterCpuParticipant(component, std::move(recipes), std::move(decoded),
                                                                    count, rigidbodies, exchangeStates);
        })
        .def_static("_participants_ready", [] { return PhysicsWorld::Instance().ServiceParticipantPreparation(); })
        .def_static("_service_participant_outputs", [] { return PhysicsWorld::Instance().ServiceParticipantOutputs(); })
        .def_static(
            "compute_penetration",
            [](const Collider &a, const glm::vec3 &pa, const glm::quat &qa, const Collider &b, const glm::vec3 &pb,
               const glm::quat &qb) {
                RequireFinite(pa, "position_a");
                RequireFinite(pb, "position_b");
                RequireOrientation(qa);
                RequireOrientation(qb);
                return PhysicsWorld::Instance().ComputePenetration(a, pa, qa, b, pb, qb);
            },
            "collider_a"_a, "position_a"_a, "rotation_a"_a, "collider_b"_a, "position_b"_a, "rotation_b"_a,
            "Pure primitive geometry query at supplied world poses; returns None or separation/contact data")
        .def_static("prepare_rigidbody_states", &PrepareRigidbodyStates, "rigidbodies"_a, "fields"_a = py::none(),
                    "Prepare the next fixed step's CPU motion observation for these bodies")
        .def_static("_prepare_rigidbody_states_seq", &PrepareRigidbodyStatesSequence, "rigidbodies"_a,
                    "fields"_a = py::none(), "Fast C++ sequence path for prepare_rigidbody_states")
        .def_static("prepare_rigidbody_states_ids", &PrepareRigidbodyStatesIds, "component_ids"_a,
                    "fields"_a = py::none(),
                    "Prepare the next fixed step's CPU motion observation from a 1D uint64 Rigidbody component_id array")
        .def_static("get_rigidbody_states_ids", &GetRigidbodyStatesIds, "component_ids"_a, "output"_a = py::none(),
                    "fields"_a = py::none(),
                    "Read selected solver fields in input order from a 1D uint64 Rigidbody component_id array")
        .def_static("configure_rigidbody_batch", &ConfigureRigidbodyBatch, "objects"_a, "local_positions"_a,
                    "local_rotations"_a, "box_sizes"_a, "masses"_a, "drags"_a, "angular_drags"_a, "velocities"_a,
                    "angular_velocities"_a, "names"_a = py::none(), "return_body_ids"_a = false,
                    "Batch-configure local pose, BoxCollider size, Rigidbody parameters/velocities, and activate GameObjects")
        .def_static("get_rigidbody_states", &GetRigidbodyStates, "rigidbodies"_a, "output"_a = py::none(),
                    "fields"_a = py::none(),
                    "Write selected solver fields in input body order; None selects the seven float fields")
        .def_static("_get_rigidbody_states_seq", &GetRigidbodyStatesSequence, "rigidbodies"_a, "output"_a = py::none(),
                    "fields"_a = py::none(),
                    "Fast C++ sequence path for get_rigidbody_states")
        .def_static("reset_rigidbodies", &ResetRigidbodies, "rigidbodies"_a, "state"_a,
                    "Reset resident body poses/velocities and solver history between completed fixed steps")
        .def_static("_write_rigidbody_state_buffers", &WriteRigidbodyStateBuffers, "rigidbodies"_a, "output"_a,
                    "fields"_a = py::none(),
                    "Gather solver state on GPU and write resident buffers under one immutable snapshot")
        .def_static("_write_rigidbody_state_and_box_state_buffers", &WriteRigidbodyStateAndBoxStateBuffers,
                    "rigidbodies"_a, "state_output"_a, "box_output"_a, "query_triggers"_a = false,
                    "Gather rigidbody and flattened BoxCollider state under one immutable GPU snapshot")
        .def_static("get_rigidbody_box_states", &GetRigidbodyBoxStates, "rigidbodies"_a, "output"_a = py::none(),
                    "query_triggers"_a = false,
                    "Write flattened world-space BoxCollider descriptors and source body indices")
        .def_static("_write_rigidbody_box_state_buffers", &WriteRigidbodyBoxStateBuffers, "rigidbodies"_a, "output"_a,
                    "query_triggers"_a = false, "Gather flattened BoxCollider descriptors on GPU into resident buffers")
        .def_static("_query_rigidbody_box_state_buffers", &QueryRigidbodyBoxStateBuffers, "minimum"_a, "maximum"_a,
                    "layer_mask"_a, "query_triggers"_a, "output"_a,
                    "Query candidates and write their flattened BoxCollider state from the same GPU snapshot")
        .def_static("_query_rigidbody_state_and_box_state_buffers", &QueryRigidbodyStateAndBoxStateBuffers, "minimum"_a,
                    "maximum"_a, "layer_mask"_a, "query_triggers"_a, "state_output"_a, "box_output"_a,
                    "Query candidates and write rigidbody plus BoxCollider state from one immutable GPU snapshot")
        .def_static("_query_rigidbody_state_and_box_state_arrays", &QueryRigidbodyStateAndBoxStateArrays, "minimum"_a,
                    "maximum"_a, "layer_mask"_a, "query_triggers"_a, "state_output"_a, "box_output"_a,
                    "Query candidates and write authoritative rigidbody plus BoxCollider state into CPU arrays")
        .def_static("apply_rigidbody_impulses", &ApplyRigidbodyImpulses, "rigidbodies"_a,
                    py::arg("linear_impulses").noconvert(), py::arg("angular_impulses").noconvert(),
                    "expected_body_ids"_a = py::none(), "expected_shape_revisions"_a = py::none(),
                    "Apply world-space impulses after all optional body/shape identities have been validated")
        .def_static("_apply_rigidbody_impulse_buffers", &ApplyRigidbodyImpulseBuffers, "rigidbodies"_a,
                    "linear_impulses"_a, "angular_impulses"_a,
                    "Read resident GPU feedback buffers together and apply their valid body prefix")
        .def_static("_apply_rigidbody_packed_impulse_buffer", &ApplyRigidbodyPackedImpulseBuffer, "rigidbodies"_a,
                    "packed_impulses"_a, "byte_offset"_a = uint64_t{0}, "expected_body_ids"_a = py::none(),
                    "expected_shape_revisions"_a = py::none(),
                    "Queue packed 6-float-per-body GPU impulses directly on InxPhyGpu or fallback on CPU Jolt")
        .def_static(
            "_get_articulation_counts",
            [](const std::vector<ArticulationBody *> &links) {
                return PhysicsWorld::Instance().GetArticulationGeneralizedCounts(links);
            },
            "links"_a)
        .def_static(
            "_read_articulation_states",
            [](const std::vector<ArticulationBody *> &links) {
                auto [qpos, qvel] = PhysicsWorld::Instance().ReadArticulationGeneralizedStates(links);
                py::array_t<float> qpArr(static_cast<py::ssize_t>(qpos.size()));
                py::array_t<float> qvArr(static_cast<py::ssize_t>(qvel.size()));
                if (!qpos.empty())
                    std::memcpy(qpArr.mutable_data(), qpos.data(), qpos.size() * sizeof(float));
                if (!qvel.empty())
                    std::memcpy(qvArr.mutable_data(), qvel.data(), qvel.size() * sizeof(float));
                return py::make_tuple(std::move(qpArr), std::move(qvArr));
            },
            "links"_a)
        .def_static(
            "_write_articulation_state_buffers",
            [](const std::vector<ArticulationBody *> &links, const std::shared_ptr<rhi::ComputeBuffer> &qposOut,
               uint64_t qposByteOffset, const std::shared_ptr<rhi::ComputeBuffer> &qvelOut, uint64_t qvelByteOffset) {
                PhysicsWorld::Instance().WriteArticulationGeneralizedStateBuffers(
                    links, qposOut, static_cast<size_t>(qposByteOffset), qvelOut, static_cast<size_t>(qvelByteOffset));
            },
            "links"_a, "qpos_out"_a, "qpos_byte_offset"_a, "qvel_out"_a, "qvel_byte_offset"_a)
        .def_static(
            "_apply_articulation_force_buffer",
            [](const std::vector<ArticulationBody *> &links, const std::shared_ptr<rhi::ComputeBuffer> &qfrcIn,
               uint64_t byteOffset) {
                PhysicsWorld::Instance().ApplyArticulationGeneralizedForceBuffer(
                    links, qfrcIn, static_cast<size_t>(byteOffset));
            },
            "links"_a, "qfrc_in"_a, "byte_offset"_a = uint64_t{0})
        .def_static(
            "_apply_articulation_forces_host",
            [](const std::vector<ArticulationBody *> &links,
               py::array_t<float, py::array::c_style | py::array::forcecast> forces) {
                PhysicsWorld::Instance().ApplyArticulationGeneralizedForcesHost(
                    links, forces.data(), static_cast<size_t>(forces.size()));
            },
            "links"_a, "forces"_a)
        .def_static(
            "set_contact_event_stream_enabled",
            [](bool enabled, bool includeTriggers) {
                PhysicsWorld::Instance().SetContactEventStreamEnabled(enabled, includeTriggers);
            },
            "enabled"_a, "include_triggers"_a = false,
            "Enable the resolved fixed-step contact stream for custom solvers")
        .def_static("get_contact_events", &GetContactEvents, "min_relative_speed"_a = 0.0,
                    "Return resolved contact events from the most recent completed fixed step")
        .def_static(
            "set_contact_impulse_stream_enabled",
            [](bool enabled) { PhysicsWorld::Instance().SetContactImpulseStreamEnabled(enabled); }, "enabled"_a,
            "Enable the actual solved contact impulse stream for custom solvers")
        .def_static("get_contact_impulses", &GetContactImpulses,
                    "Return actual velocity-solver contact impulses from the most recent fixed step")
        .def_static(
            "query_rigidbodies_in_bounds",
            [](const glm::vec3 &minimum, const glm::vec3 &maximum, std::optional<uint32_t> requestedMask,
               bool queryTriggers) {
                const uint32_t layerMask = ResolveQueryLayerMask(requestedMask);
                RequireFinite(minimum, "minimum");
                RequireFinite(maximum, "maximum");
                if (minimum.x > maximum.x || minimum.y > maximum.y || minimum.z > maximum.z)
                    throw py::value_error("minimum must not exceed maximum on any axis");
                py::list result;
                for (Rigidbody *body :
                     PhysicsWorld::Instance().QueryRigidbodiesInBounds(minimum, maximum, layerMask, queryTriggers))
                    result.append(py::cast(body, py::return_value_policy::reference));
                return result;
            },
            "minimum"_a, "maximum"_a, "layer_mask"_a = py::none(), "query_triggers"_a = false,
            "Return Rigidbody broad-phase candidates whose body bounds intersect a world AABB")
        .def_property_readonly_static("body_count", [](py::object) { return PhysicsWorld::Instance().GetBodyCount(); })
        .def_property_readonly_static(
            "query_generation", [](py::object) { return PhysicsWorld::Instance().GetQueryGeneration(); },
            "Monotonic token for the currently published physics query world")
        .def_static(
            "raycast",
            [](const glm::vec3 &origin, const glm::vec3 &direction, float maxDistance,
               std::optional<uint32_t> requestedMask, bool queryTriggers) -> py::object {
                const uint32_t layerMask = ResolveQueryLayerMask(requestedMask);
                RequireFinite(origin, "origin");
                RequireDirectionAndDistance(direction, maxDistance);
                RaycastHit hit;
                if (PhysicsWorld::Instance().Raycast(origin, direction, maxDistance, hit, layerMask, queryTriggers)) {
                    return py::cast(hit);
                }
                return py::none();
            },
            "origin"_a, "direction"_a, "max_distance"_a = 1000.0f, "layer_mask"_a = py::none(),
            "query_triggers"_a = true, "Cast a ray. Returns RaycastHit or None.")
        .def_static(
            "_sample_pointer_hover",
            [](const glm::vec3 &origin, const glm::vec3 &direction, uint32_t layers) {
                RaycastHit hit;
                const bool ready = PhysicsWorld::Instance().SamplePointerHover(origin, direction, layers, hit);
                return py::make_tuple(ready, ready && hit.bodyId != UINT32_MAX ? py::cast(hit) : py::none());
            })
        .def_static("_cancel_pointer_hover", [] { PhysicsWorld::Instance().CancelPointerHover(); })
        .def_static("raycast_into", &RaycastInto, "origins"_a.noconvert(), "directions"_a.noconvert(), "output"_a,
                    "max_distance"_a = 1000.0f, "layer_mask"_a = py::none(), "query_triggers"_a = true)
        .def_static("raycast_into", &RaycastFromDevice, "origins"_a.noconvert(), "directions"_a.noconvert(),
                    "output"_a, "max_distance"_a = 1000.0f, "layer_mask"_a = py::none(), "query_triggers"_a = true)
        .def_static("raycast_batch", &RaycastBatch, "origins"_a.noconvert(), "directions"_a.noconvert(), "output"_a,
                    "max_distance"_a = 1000.0f, "layer_mask"_a = py::none(), "query_triggers"_a = true,
                    "profile"_a = false,
                    "Cast float32 (N, 3) rays into caller-owned numeric result arrays without per-hit Python objects.")
        .def_static(
            "raycast_all",
            [](const glm::vec3 &origin, const glm::vec3 &direction, float maxDistance,
               std::optional<uint32_t> requestedMask, bool queryTriggers) {
                const uint32_t layerMask = ResolveQueryLayerMask(requestedMask);
                RequireFinite(origin, "origin");
                RequireDirectionAndDistance(direction, maxDistance);
                return PhysicsWorld::Instance().RaycastAll(origin, direction, maxDistance, layerMask, queryTriggers);
            },
            "origin"_a, "direction"_a, "max_distance"_a = 1000.0f, "layer_mask"_a = py::none(),
            "query_triggers"_a = true, "Cast a ray and return all hits.")
        // ---- Overlap queries ----
        .def_static(
            "overlap_sphere",
            [](const glm::vec3 &center, float radius, std::optional<uint32_t> requestedMask, bool queryTriggers) {
                const uint32_t layerMask = ResolveQueryLayerMask(requestedMask);
                RequireFinite(center, "center");
                RequirePositive(radius, "radius");
                return BorrowedColliderList(
                    PhysicsWorld::Instance().OverlapSphere(center, radius, layerMask, queryTriggers));
            },
            "center"_a, "radius"_a, "layer_mask"_a = py::none(), "query_triggers"_a = true,
            "Find all colliders within a sphere. Returns list of Collider.")
        .def_static(
            "overlap_box",
            [](const glm::vec3 &center, const glm::vec3 &halfExtents, const glm::quat &orientation,
               std::optional<uint32_t> requestedMask, bool queryTriggers) {
                const uint32_t layerMask = ResolveQueryLayerMask(requestedMask);
                RequireFinite(center, "center");
                RequirePositiveExtents(halfExtents);
                RequireOrientation(orientation);
                return BorrowedColliderList(
                    PhysicsWorld::Instance().OverlapBox(center, halfExtents, orientation, layerMask, queryTriggers));
            },
            "center"_a, "half_extents"_a, "orientation"_a = glm::quat(1.0f, 0.0f, 0.0f, 0.0f),
            "layer_mask"_a = py::none(), "query_triggers"_a = true,
            "Find all colliders within an oriented box. Returns list of Collider.")
        .def_static(
            "overlap_capsule",
            [](const glm::vec3 &point0, const glm::vec3 &point1, float radius, std::optional<uint32_t> requestedMask,
               bool queryTriggers) {
                const uint32_t layerMask = ResolveQueryLayerMask(requestedMask);
                RequireFinite(point0, "point0");
                RequireFinite(point1, "point1");
                RequirePositive(radius, "radius");
                return BorrowedColliderList(
                    PhysicsWorld::Instance().OverlapCapsule(point0, point1, radius, layerMask, queryTriggers));
            },
            "point0"_a, "point1"_a, "radius"_a, "layer_mask"_a = py::none(), "query_triggers"_a = true,
            "Find all colliders within a capsule. Returns list of Collider.")
        // ---- Shape casts ----
        .def_static(
            "sphere_cast",
            [](const glm::vec3 &origin, float radius, const glm::vec3 &direction, float maxDistance,
               std::optional<uint32_t> requestedMask, bool queryTriggers) -> py::object {
                const uint32_t layerMask = ResolveQueryLayerMask(requestedMask);
                RequireFinite(origin, "origin");
                RequirePositive(radius, "radius");
                RequireDirectionAndDistance(direction, maxDistance);
                RaycastHit hit;
                if (PhysicsWorld::Instance().SphereCast(origin, radius, direction, maxDistance, hit, layerMask,
                                                        queryTriggers))
                    return py::cast(hit);
                return py::none();
            },
            "origin"_a, "radius"_a, "direction"_a, "max_distance"_a = 1000.0f, "layer_mask"_a = py::none(),
            "query_triggers"_a = true, "Cast a sphere and return closest RaycastHit or None.")
        .def_static(
            "box_cast",
            [](const glm::vec3 &center, const glm::vec3 &halfExtents, const glm::vec3 &direction,
               const glm::quat &orientation, float maxDistance, std::optional<uint32_t> requestedMask,
               bool queryTriggers) -> py::object {
                const uint32_t layerMask = ResolveQueryLayerMask(requestedMask);
                RequireFinite(center, "center");
                RequirePositiveExtents(halfExtents);
                RequireDirectionAndDistance(direction, maxDistance);
                RequireOrientation(orientation);
                RaycastHit hit;
                if (PhysicsWorld::Instance().BoxCast(center, halfExtents, direction, orientation, maxDistance, hit,
                                                     layerMask, queryTriggers))
                    return py::cast(hit);
                return py::none();
            },
            "center"_a, "half_extents"_a, "direction"_a, "orientation"_a = glm::quat(1.0f, 0.0f, 0.0f, 0.0f),
            "max_distance"_a = 1000.0f, "layer_mask"_a = py::none(), "query_triggers"_a = true,
            "Cast a box and return closest RaycastHit or None.")
        .def_static(
            "sweep_box",
            [](const BoxCollider &collider, const glm::vec3 &position, const glm::quat &rotation,
               const glm::vec3 &displacement) -> py::object {
                RequireFinite(position, "position");
                RequireFinite(displacement, "displacement");
                RequireOrientation(rotation);
                RaycastHit hit;
                if (PhysicsWorld::Instance().SweepBox(collider, position, rotation, displacement, hit))
                    return py::cast(hit);
                return py::none();
            },
            "collider"_a, "position"_a, "rotation"_a, "displacement"_a,
            "Sweep a BoxCollider at a proposed pose and return the first blocking hit.")
        .def_static(
            "capsule_cast",
            [](const glm::vec3 &point0, const glm::vec3 &point1, float radius, const glm::vec3 &direction,
               float maxDistance, std::optional<uint32_t> requestedMask, bool queryTriggers) -> py::object {
                const uint32_t layerMask = ResolveQueryLayerMask(requestedMask);
                RequireFinite(point0, "point0");
                RequireFinite(point1, "point1");
                RequirePositive(radius, "radius");
                RequireDirectionAndDistance(direction, maxDistance);
                RaycastHit hit;
                if (PhysicsWorld::Instance().CapsuleCast(point0, point1, radius, direction, maxDistance, hit, layerMask,
                                                         queryTriggers))
                    return py::cast(hit);
                return py::none();
            },
            "point0"_a, "point1"_a, "radius"_a, "direction"_a, "max_distance"_a = 1000.0f, "layer_mask"_a = py::none(),
            "query_triggers"_a = true, "Cast a capsule and return closest RaycastHit or None.")
        // ---- Gravity ----
        .def_static(
            "get_gravity", [] { return PhysicsWorld::Instance().GetGravity(); }, "Get the global gravity vector.")
        .def_static(
            "set_gravity", [](const glm::vec3 &gravity) { PhysicsWorld::Instance().SetGravity(gravity); }, "gravity"_a,
            "Set the global gravity vector.")
        // ---- Ignore layer collision ----
        .def_static(
            "ignore_layer_collision",
            [](int layer1, int layer2, bool ignore) {
                TagLayerManager::Instance().SetLayersCollide(layer1, layer2, !ignore);
            },
            "layer1"_a, "layer2"_a, "ignore"_a = true, "Set whether two layers should ignore collisions.")
        .def_static(
            "get_ignore_layer_collision",
            [](int layer1, int layer2) -> bool {
                return !TagLayerManager::Instance().GetLayersCollide(layer1, layer2);
            },
            "layer1"_a, "layer2"_a, "Check if two layers ignore collisions.")
        .def_static(
            "ignore_collision",
            [](Collider *collider1, Collider *collider2, bool ignore) {
                PhysicsWorld::Instance().SetColliderPairIgnored(collider1, collider2, ignore);
            },
            "collider1"_a, "collider2"_a, "ignore"_a = true,
            "Set whether one exact Collider pair should ignore contacts.")
        .def_static(
            "get_ignore_collision",
            [](Collider *collider1, Collider *collider2) {
                return PhysicsWorld::Instance().GetColliderPairIgnored(collider1, collider2);
            },
            "collider1"_a, "collider2"_a, "Check whether one exact Collider pair ignores contacts.")
        // ---- Transform sync (Unity: Physics.SyncTransforms) ----
        .def_static(
            "sync_transforms", []() { SceneManager::Instance().SyncTransforms(); },
            "Apply all pending Transform changes to the physics engine.\n"
            "Call before same-frame physics queries (raycast, overlap) when you have\n"
            "moved objects in Update and need up-to-date collision geometry.\n"
            "Unity equivalent: Physics.SyncTransforms()")
        .def_static(
            "_sync_dragged_transforms",
            []() {
                auto &manager = SceneManager::Instance();
                manager.SyncDraggedTransforms(manager.IsPlaying() && !manager.IsPaused() ? manager.GetFixedTimeStep() : 0.0f);
            },
            "Editor-only drag drive: publish transform targets with contact velocity during play.")
        .def_static(
            "get_actor_count", []() { return PhysicsECSStore::Instance().GetAliveActorCount(); },
            "Get the number of live PhysicsActor slots.");

    // ====================================================================
    // Register component type casters in ComponentBindingRegistry
    // ====================================================================
    // Access the singleton (defined in BindingScene.cpp, same TU linkage via static)
    // We use an extern-style approach: call the lambdas that do dynamic_cast
    // The registry is populated after RegisterSceneBindings runs.
    // To avoid header coupling, we register via a post-init hook.
}

} // namespace infernux
