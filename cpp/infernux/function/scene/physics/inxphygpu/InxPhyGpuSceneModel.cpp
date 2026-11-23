// SPDX-FileCopyrightText: 2026 Infernux contributors
// SPDX-License-Identifier: Apache-2.0

#include "InxPhyGpuSceneModel.h"

#include "../PhysicsShapeLeaves.h"

#include <Jolt/Physics/Collision/Shape/BoxShape.h>
#include <Jolt/Physics/Collision/Shape/CapsuleShape.h>
#include <Jolt/Physics/Collision/Shape/ConvexHullShape.h>
#include <Jolt/Physics/Collision/Shape/CylinderShape.h>
#include <Jolt/Physics/Collision/Shape/MeshShape.h>
#include <Jolt/Physics/Collision/Shape/SphereShape.h>
#include <algorithm>
#include <cmath>
#include <cstring>
#include <map>
#include <numeric>
#include <set>
#include <stdexcept>
#include <tuple>
#include <type_traits>
#include <unordered_map>

namespace infernux::physics::inxphygpu
{
namespace
{
glm::vec3 Vector(JPH::RVec3Arg v)
{
    return {static_cast<float>(v.GetX()), static_cast<float>(v.GetY()), static_cast<float>(v.GetZ())};
}

glm::quat Rotation(JPH::QuatArg q)
{
    return {q.GetW(), q.GetX(), q.GetY(), q.GetZ()};
}

ModelVector Point(const glm::vec3 &v)
{
    return {v.x, v.y, v.z, 0.0f};
}

ModelPose Pose(const glm::vec3 &v, const glm::quat &q)
{
    return {Point(v), {q.w, q.x, q.y, q.z}};
}

ModelWords Bits(ModelVector values)
{
    ModelWords words;
    std::memcpy(words.data(), values.data(), sizeof(words));
    return words;
}

struct SceneJointEndpoint
{
    uint32_t body = 0;
    glm::vec3 anchor{0.0f};
    glm::quat orientation{1.0f, 0.0f, 0.0f, 0.0f};
    float inverseMass = 0.0f;
    float inverseInertia = 0.0f;
};

SceneJointEndpoint BindSceneJointEndpoint(const InxPhyGpuModel &model, const std::vector<InxPhyGpuSceneActor> &actors,
                                          uint32_t actorIndex, const InxPhyGpuSceneJointFrame &frame)
{
    if (actorIndex == NoModelIndex)
        return {0, frame.anchor, frame.orientation};
    const auto &actor = actors.at(actorIndex);
    SceneJointEndpoint endpoint{model.bodyRows[actorIndex], frame.anchor, frame.orientation};
    for (glm::length_t axis = 0; axis < 3; ++axis) {
        const auto scale = actor.scale[axis];
        const auto bind = frame.bindScale[axis];
        if (scale == bind)
            continue;
        endpoint.anchor[axis] =
            bind == 0.0f ? frame.anchor[axis] + frame.localAnchor[axis] * scale : frame.anchor[axis] * (scale / bind);
    }
    if (actor.mass) {
        const auto axes = actor.mass->inverse;
        endpoint.inverseInertia = (axes.GetX() + axes.GetY() + axes.GetZ()) / 3.0f;
        const auto offset = endpoint.anchor - Vector(JPH::RVec3(actor.shape->GetCenterOfMass()));
        endpoint.inverseMass =
            1.0f / actor.mass->mass + (2.0f / 3.0f) * glm::dot(offset, offset) * endpoint.inverseInertia;
    }
    return endpoint;
}

InxPhyGpuSceneJointReference CaptureSceneJointReference(const std::vector<InxPhyGpuSceneActor> &actors,
                                                        const InxPhyGpuSceneJoint &joint)
{
    const auto &owner = actors.at(joint.ownerActor);
    const auto point = owner.position + owner.rotation * joint.ownerAnchor;
    const auto *hinge = std::get_if<InxPhyGpuSceneHinge>(&joint.settings);
    const auto *slider = std::get_if<InxPhyGpuSceneSlider>(&joint.settings);
    const auto *distance = std::get_if<InxPhyGpuSceneDistance>(&joint.settings);
    const auto *swing = std::get_if<SwingTwistJointSettings>(&joint.settings);
    const auto *six = std::get_if<SixDOFJointSettings>(&joint.settings);
    glm::quat rotation = owner.rotation;
    if (hinge || slider) {
        const auto axis = hinge ? hinge->axis : slider->axis;
        const auto minimum = hinge ? hinge->minimum : slider->minimum;
        const auto maximum = hinge ? hinge->maximum : slider->maximum;
        if (glm::dot(axis, axis) <= 1e-12f || minimum > maximum)
            throw std::invalid_argument("inxphygpu axial scene joint requires a nonzero axis and ordered limits");
        const auto z = glm::normalize(axis);
        const auto up = std::abs(z.y) < 0.9f ? glm::vec3(0, 1, 0) : glm::vec3(1, 0, 0);
        const auto x = glm::normalize(glm::cross(up, z));
        rotation *= glm::quat_cast(glm::mat3(x, glm::cross(z, x), z));
    } else if (swing) {
        const auto x = glm::normalize(swing->twistAxis);
        const auto y = glm::normalize(glm::cross(swing->planeAxis, x));
        rotation *= glm::normalize(glm::quat_cast(glm::mat3(x, y, glm::cross(x, y))));
    } else if (six) {
        const auto x = glm::normalize(six->axis);
        const auto z = glm::normalize(glm::cross(x, six->secondaryAxis));
        rotation *= glm::normalize(glm::quat_cast(glm::mat3(x, glm::cross(z, x), z)));
    }
    const auto encode = [&](uint32_t actorRow, const glm::vec3 &anchor, const glm::vec3 &localAnchor) {
        if (actorRow == NoModelIndex)
            return InxPhyGpuSceneJointFrame{anchor, rotation};
        const auto &actor = actors.at(actorRow);
        const auto inverse = glm::conjugate(actor.rotation);
        return InxPhyGpuSceneJointFrame{inverse * (anchor - actor.position), inverse * rotation, actor.scale,
                                        localAnchor};
    };
    auto connectedPoint = point;
    if (distance) {
        connectedPoint = distance->connectedAnchor;
        if (joint.connectedActor != NoModelIndex) {
            const auto &connected = actors.at(joint.connectedActor);
            connectedPoint = connected.position + connected.rotation * connectedPoint;
        }
    }
    return {encode(joint.ownerActor, point, joint.ownerLocalAnchor),
            encode(joint.connectedActor, connectedPoint, distance ? distance->localAnchor : glm::vec3(0.0f)),
            glm::length(connectedPoint - point)};
}

void BindSceneJoints(InxPhyGpuSceneModel &scene, const std::vector<InxPhyGpuSceneActor> &actors,
                     const std::vector<InxPhyGpuSceneJoint> &joints)
{
    constexpr size_t descriptorWords = 10;
    auto &model = scene.model;
    scene.jointBindings.resize(joints.size());
    auto &parameters = model.initialSceneJointParameters;
    std::vector<ModelWords> descriptors(1), support;
    std::vector<size_t> ordered(joints.size());
    std::iota(ordered.begin(), ordered.end(), size_t{0});
    std::stable_partition(ordered.begin(), ordered.end(), [&](size_t index) {
        return !std::holds_alternative<SixDOFJointSettings>(joints[index].settings);
    });
    uint32_t sixCount = 0, deviceAnchorCount = 0;
    for (const auto index : ordered) {
        const auto &joint = joints[index];
        const auto *hinge = std::get_if<InxPhyGpuSceneHinge>(&joint.settings);
        const auto *slider = std::get_if<InxPhyGpuSceneSlider>(&joint.settings);
        const auto *distance = std::get_if<InxPhyGpuSceneDistance>(&joint.settings);
        const auto *swing = std::get_if<SwingTwistJointSettings>(&joint.settings);
        const auto *six = std::get_if<SixDOFJointSettings>(&joint.settings);
        auto reference = joint.reference ? *joint.reference : CaptureSceneJointReference(actors, joint);
        reference.captureWorldAnchor |= joint.captureWorldAnchor;
        const auto a = BindSceneJointEndpoint(model, actors, joint.ownerActor, reference.owner);
        const auto b = BindSceneJointEndpoint(model, actors, joint.connectedActor, reference.connected);
        if (a.body == b.body)
            throw std::invalid_argument("Scene joint must join different inxphygpu bodies");
        if (a.inverseMass + b.inverseMass == 0.0f)
            continue;

        const auto first = static_cast<uint32_t>(support.size());
        for (const auto &[bodyRow, side] : {std::pair{a.body, 1u}, std::pair{b.body, 2u}}) {
            const auto &dofs = model.bodies[bodyRow].dofs;
            for (uint32_t local = dofs[1]; local-- > 0;)
                support.push_back({dofs[0] + local, side, local >= 3 ? bodyRow : NoModelIndex, 0});
        }
        const auto id = static_cast<uint32_t>((descriptors.size() - 1) / descriptorWords);
        const auto kind = static_cast<InxPhyGpuSceneJointKind>(joint.settings.index());
        const auto parameterOffset = static_cast<uint32_t>(parameters.size());
        scene.jointBindings[index] = {
            id,
            kind,
            distance && distance->autoDistance,
            parameterOffset,
            reference,
            {a.inverseMass > 0.0f ? a.body : NoModelIndex, b.inverseMass > 0.0f ? b.body : NoModelIndex}};
        descriptors.push_back({id, a.body, b.body, static_cast<uint32_t>(support.size()) - first});
        const uint32_t equalityRows = (distance || six) ? 0u : (swing ? 3u : (hinge || slider ? 5u : 6u));
        descriptors.push_back({a.body, b.body, first, equalityRows});
        descriptors.push_back(Bits({0.95f, 0.99f, 0.001f, 0.5f}));
        descriptors.push_back(Bits({0.02f, 1.0f, 2.0f, 0.0f}));
        descriptors.push_back(Bits({a.anchor.x, a.anchor.y, a.anchor.z, 1.0f}));
        descriptors.push_back(Bits(Point(b.anchor)));
        descriptors.push_back(Bits(Pose({}, a.orientation).rotation));
        descriptors.push_back(Bits(Pose({}, b.orientation).rotation));
        auto weights = Bits({0.0f, 0.0f, a.inverseMass + b.inverseMass, a.inverseInertia + b.inverseInertia});
        weights[0] = model.bodies[a.body].subtree[0];
        weights[1] = model.bodies[b.body].subtree[0];
        descriptors.push_back(weights);
        descriptors.push_back({static_cast<uint32_t>(kind), parameterOffset, 0, NoModelIndex});
        if (hinge) {
            parameters.push_back(InxPhyGpuJointLimits{hinge->useLimits, hinge->minimum, hinge->maximum}.Pack());
            for (const auto &word : hinge->drive.Pack())
                parameters.push_back(Bits(word));
        } else if (slider) {
            parameters.push_back(InxPhyGpuJointLimits{slider->useLimits, slider->minimum, slider->maximum}.Pack());
        } else if (distance) {
            const auto rest = reference.distance;
            const auto minimum = distance->autoDistance ? rest : distance->minimum;
            const auto maximum = distance->autoDistance ? rest : distance->maximum;
            parameters.push_back(InxPhyGpuJointLimits{true, minimum, maximum}.Pack());
            parameters.push_back(Bits({distance->stiffness, distance->damping, 0.0f, 0.0f}));
        } else if (swing) {
            const InxPhyGpuSwingTwistParameters packed(*swing);
            parameters.insert(parameters.end(), packed.controls.begin(), packed.controls.end());
            for (const auto &word : packed.targets.Pack())
                parameters.push_back(Bits(word));
        } else if (six) {
            const auto packed = PackSixDOFControls(*six);
            parameters.insert(parameters.end(), packed.begin(), packed.end());
            ++sixCount;
        }
        if (hinge || swing || six) {
            const auto poseTargetOffset = static_cast<uint32_t>(parameters.size());
            scene.jointBindings[index].poseTargetOffset = poseTargetOffset;
            descriptors.back()[2] = poseTargetOffset;
            parameters.emplace_back();
        }
        if (reference.captureWorldAnchor) {
            const auto offset = static_cast<uint32_t>(parameters.size());
            scene.jointBindings[index].worldAnchorOffset = offset;
            descriptors.back()[3] = offset;
            parameters.push_back(Bits(Point(b.anchor)));
            parameters.push_back(Bits(Pose({}, b.orientation).rotation));
            ++deviceAnchorCount;
        }
    }
    const auto count = static_cast<uint32_t>((descriptors.size() - 1) / descriptorWords);
    if (count == 0)
        return;
    // The shared scene kernel has a parameter binding even for an all-fixed model.
    if (parameters.empty())
        parameters.emplace_back();
    descriptors[0] = {count, static_cast<uint32_t>(parameters.size()), sixCount, deviceAnchorCount};
    for (size_t row = 2; row < descriptors.size(); row += descriptorWords)
        descriptors[row][2] += static_cast<uint32_t>(descriptors.size());
    descriptors.insert(descriptors.end(), support.begin(), support.end());
    model.sceneJoints = std::move(descriptors);
}

std::shared_ptr<const InxPhyGpuConvexHull> CookHull(const JPH::ConvexHullShape &shape)
{
    auto hull = std::make_shared<InxPhyGpuConvexHull>();
    hull->vertices.reserve(shape.GetNumPoints());
    for (uint32_t vertex = 0; vertex < shape.GetNumPoints(); ++vertex)
        hull->vertices.push_back(Point(Vector(JPH::RVec3(shape.GetPoint(vertex)))));
    hull->faces.reserve(shape.GetNumFaces());
    for (uint32_t index = 0; index < shape.GetNumFaces(); ++index) {
        auto &face = hull->faces.emplace_back();
        face.vertices.resize(shape.GetNumVerticesInFace(index));
        shape.GetFaceVertices(index, static_cast<uint32_t>(face.vertices.size()), face.vertices.data());
        face.normal = Point(Vector(JPH::RVec3(shape.GetPlanes()[index].GetNormal())));
    }
    return hull;
}

std::shared_ptr<const InxPhyGpuTriangleMesh> CookTriangleMesh(const JPH::MeshShape &shape)
{
    JPH::Array<JPH::MeshShape::TriangleData> triangles;
    shape.GetTriangleData(triangles);
    auto mesh = std::make_shared<InxPhyGpuTriangleMesh>();
    mesh->faces.reserve(triangles.size());
    mesh->features.reserve(triangles.size());
    std::map<std::array<float, 3>, uint32_t> vertexIndices;
    for (const auto &triangle : triangles) {
        auto &face = mesh->faces.emplace_back();
        const std::array points{triangle.mV0, triangle.mV1, triangle.mV2};
        for (size_t corner = 0; corner < points.size(); ++corner) {
            const auto point = Vector(JPH::RVec3(points[corner]));
            const auto [index, fresh] = vertexIndices.try_emplace(std::array{point.x, point.y, point.z},
                                                                  static_cast<uint32_t>(mesh->vertices.size()));
            if (fresh)
                mesh->vertices.push_back(point);
            face[corner] = index->second;
        }
        mesh->features.push_back(
            {triangle.mSubShapeID.GetValue(), triangle.mActiveEdges, shape.GetTriangleUserData(triangle.mSubShapeID)});
    }
    return mesh;
}

struct GeometryCache
{
    std::unordered_map<const JPH::Shape *, std::shared_ptr<const InxPhyGpuConvexHull>> hulls;
    std::unordered_map<const JPH::Shape *, std::shared_ptr<const InxPhyGpuTriangleMesh>> meshes;
};

InxPhyGpuGeometryType CookGeometry(const JPH::TransformedShape &leaf, InxPhyGpuCollisionGeometry &geometry,
                                   GeometryCache &cache)
{
    const auto &shape = *leaf.mShape;
    switch (shape.GetSubType()) {
    case JPH::EShapeSubType::Sphere: {
        const float radius = static_cast<const JPH::SphereShape &>(shape).GetRadius();
        geometry.size = {radius, 0.0f, 0.0f, 0.0f};
        geometry.halfExtent = {radius, radius, radius, 0.0f};
        geometry.radius = radius;
        return Sphere;
    }
    case JPH::EShapeSubType::Box: {
        const auto &box = static_cast<const JPH::BoxShape &>(shape);
        const auto half = Vector(JPH::RVec3(box.GetHalfExtent()));
        geometry.size = geometry.halfExtent = Point(half);
        geometry.size[3] = box.GetConvexRadius();
        geometry.radius = glm::length(half);
        return Box;
    }
    case JPH::EShapeSubType::Capsule: {
        const auto &capsule = static_cast<const JPH::CapsuleShape &>(shape);
        const float radius = capsule.GetRadius(), halfHeight = capsule.GetHalfHeightOfCylinder();
        geometry.size = {radius, halfHeight, 0.0f, 0.0f};
        geometry.halfExtent = {radius, radius, halfHeight + radius, 0.0f};
        geometry.radius = halfHeight + radius;
        return Capsule;
    }
    case JPH::EShapeSubType::Cylinder: {
        const auto &cylinder = static_cast<const JPH::CylinderShape &>(shape);
        const float radius = cylinder.GetRadius(), halfHeight = cylinder.GetHalfHeight();
        geometry.size = {radius, halfHeight, 0.0f, 0.0f};
        geometry.halfExtent = {radius, radius, halfHeight, 0.0f};
        geometry.radius = std::hypot(radius, halfHeight);
        return Cylinder;
    }
    case JPH::EShapeSubType::ConvexHull: {
        auto &hull = cache.hulls[&shape];
        if (!hull)
            hull = CookHull(static_cast<const JPH::ConvexHullShape &>(shape));
        geometry.hull = hull;
        return Hull;
    }
    case JPH::EShapeSubType::Mesh: {
        const auto &mesh = static_cast<const JPH::MeshShape &>(shape);
        const auto pathBits = leaf.mSubShapeIDCreator.GetNumBitsWritten();
        if (mesh.GetSubShapeIDBitsRecursive() + pathBits > JPH::SubShapeID::MaxBits)
            throw std::invalid_argument("Collider mesh subshape path exceeds the native ID size");
        auto &cooked = cache.meshes[&shape];
        if (!cooked)
            cooked = CookTriangleMesh(mesh);
        geometry.mesh = cooked;
        geometry.meshPath = leaf.mSubShapeIDCreator.GetID().GetValue();
        geometry.meshPathBits = pathBits;
        return TriangleMesh;
    }
    default:
        throw std::invalid_argument("Collider shape is not supported by the native inxphygpu scene model");
    }
}
} // namespace

std::vector<ModelWords> CookInxPhyGpuPair(const InxPhyGpuQueryShape &first, const InxPhyGpuQueryShape &second)
{
    InxPhyGpuModel model;
    model.bodies.resize(1);
    model.dimensions.layout[0] = 2;
    std::vector<InxPhyGpuCollisionGeometry> shapes;
    std::array<ModelPose, 2> poses;
    GeometryCache cache;
    uint32_t index = 0;
    for (const auto *source : {&first, &second}) {
        const auto leaves = CollectPhysicsShapeLeaves(source->shape, 1);
        if (leaves.empty())
            return {};
        if (leaves.size() != 1)
            throw std::invalid_argument("Explicit GPU Collider queries require one convex shape or triangle");
        const auto &leaf = leaves.front().shape;
        auto &shape = shapes.emplace_back();
        const auto kind = CookGeometry(leaf, shape, cache);
        if (kind == TriangleMesh && shape.mesh->faces.size() != 1)
            throw std::invalid_argument("Explicit GPU Collider queries require a convex mesh or a single triangle");
        auto rotation = source->rotation * Rotation(leaf.mShapeRotation);
        if (kind == Capsule || kind == Cylinder) {
            constexpr float halfRoot = 0.7071067811865475f;
            rotation *= glm::quat(halfRoot, -halfRoot, 0.0f, 0.0f);
        }
        // Work around the requested first body origin, even when the scene is far from world zero.
        const auto center = (source->position - first.position) +
                            source->rotation * Vector(leaf.mShapePositionCOM + source->shape.GetCenterOfMass());
        poses[index++] = Pose(center, rotation);
        model.geometries.emplace_back().indices = {0, kind, 0, 0};
    }
    auto cooked = BuildInxPhyGpuCollisionModel(model, shapes, {});
    auto words = std::move(cooked.convexData);
    if (words.empty())
        words.resize(1);
    words.front()[0] = static_cast<uint32_t>(words.size());
    for (uint32_t i = 0; i < poses.size(); ++i) {
        words.push_back(Bits(cooked.shapes[i].size));
        words.push_back(cooked.shapes[i].type);
        words.push_back(Bits(poses[i].position));
        words.push_back(Bits(poses[i].rotation));
    }
    return words;
}

ModelSixDOFControls PackSixDOFControls(const SixDOFJointSettings &s)
{
    const JointMotion motion[]{s.xMotion, s.yMotion, s.zMotion, s.angularXMotion, s.angularYMotion, s.angularZMotion};
    const JointMotorMode motor[]{s.xMotorMode,        s.yMotorMode,        s.zMotorMode,
                                 s.angularXMotorMode, s.angularYMotorMode, s.angularZMotorMode};
    const auto angularMinimum = glm::radians(s.angularLimitMinimum);
    const auto angularMaximum = glm::radians(s.angularLimitMaximum);
    constexpr float pi = 3.14159265358979323846f;
    ModelSixDOFControls controls{};
    for (int axis = 0; axis < 6; ++axis) {
        const auto bit = 2 * axis;
        const auto mode = motion[axis];
        controls[0][0] |= static_cast<uint32_t>(mode) << bit;
        controls[0][1] |= static_cast<uint32_t>(motor[axis]) << bit;
        if (axis < 3) {
            const auto minimum = mode == JointMotion::Locked ? 0.0f : s.linearLimitMinimum[axis];
            const auto maximum = mode == JointMotion::Locked ? 0.0f : s.linearLimitMaximum[axis];
            controls[1 + axis] = Bits({minimum, maximum, s.linearFrictionForce[axis], s.linearMotorMaxForce[axis]});
            controls[7 + axis] = Bits({s.linearMotorStiffness[axis], s.linearMotorDamping[axis],
                                       s.linearLimitStiffness[axis], s.linearLimitDamping[axis]});
        } else {
            const auto i = axis - 3;
            const auto minimum =
                mode == JointMotion::Locked ? 0.0f : (mode == JointMotion::Free ? -pi : angularMinimum[i]);
            const auto maximum =
                mode == JointMotion::Locked ? 0.0f : (mode == JointMotion::Free ? pi : angularMaximum[i]);
            controls[1 + axis] = Bits({minimum, maximum, s.angularFrictionTorque[i], s.angularMotorMaxTorque[i]});
            controls[7 + axis] = Bits({s.angularMotorStiffness[i], s.angularMotorDamping[i], 0.0f, 0.0f});
        }
    }
    controls[13] = Bits(Point(s.targetPosition));
    controls[14] = Bits(Point(s.targetVelocity));
    const auto q = glm::normalize(s.targetOrientation);
    controls[15] = Bits({q.w, q.x, q.y, q.z});
    controls[16] = Bits(Point(glm::radians(s.targetAngularVelocity)));
    return controls;
}

ModelJointVectors InxPhyGpuSwingTwistTargets::Pack() const
{
    const auto target = glm::normalize(orientation);
    return {{{target.w, target.x, target.y, target.z}, Point(glm::radians(angularVelocity))}};
}

InxPhyGpuSwingTwistParameters::InxPhyGpuSwingTwistParameters(const SwingTwistJointSettings &settings)
    : controls{{Bits({glm::radians(settings.minimumTwistAngle), glm::radians(settings.maximumTwistAngle),
                      glm::radians(settings.planeHalfConeAngle), glm::radians(settings.normalHalfConeAngle)}),
                {static_cast<uint32_t>(settings.swingType), static_cast<uint32_t>(settings.swingMotorMode),
                 static_cast<uint32_t>(settings.twistMotorMode), 0},
                Bits({settings.swingMotorStiffness, settings.swingMotorDamping, settings.twistMotorStiffness,
                      settings.twistMotorDamping}),
                Bits({settings.swingMotorMaxTorque, settings.twistMotorMaxTorque, settings.frictionTorque, 0.0f})}},
      targets{settings.targetOrientation, settings.targetAngularVelocity}
{
}

InxPhyGpuSceneCapture PrepareInxPhyGpuSceneActor(PhysicsActorAuthoring author)
{
    InxPhyGpuSceneCapture result{};
    result.publication = std::move(author.publication);
    auto &source = result.actor;
    source.objectId = author.objectId;
    source.shape = std::move(author.shape);
    source.position = author.position;
    source.rotation = author.rotation;
    source.scale = author.scale;
    if (const auto &body = author.body) {
        source.kinematic = body->kinematic;
        source.gravityFactor = body->gravityFactor;
        source.collisionDetectionMode = static_cast<uint32_t>(body->collisionDetectionMode);
        source.frozenAxes = (static_cast<uint32_t>(body->constraints) >> 1) & 63u;
        source.motion = {body->drag, body->angularDrag, body->maxLinearVelocity, body->maxAngularVelocity};
        if (!source.kinematic)
            source.mass = body->mass;
        source.linearVelocity = result.publication.linearVelocity.value_or(glm::vec3(0.0f));
        source.angularVelocity = result.publication.angularVelocity.value_or(glm::vec3(0.0f));
    }
    source.colliders.reserve(author.surfaces.size());
    result.surfaces.reserve(author.surfaces.size());
    for (const auto &surface : author.surfaces) {
        source.colliders.push_back({surface.colliderId, surface.generation, surface.layer, surface.collisionMask,
                                    surface.friction, surface.sensor, surface.restitution, surface.frictionCombine,
                                    surface.bounceCombine});
        result.surfaces.push_back({surface.target, surface.gameObjectId, surface.colliderId, surface.generation});
    }
    return result;
}

InxPhyGpuSceneModel BuildInxPhyGpuSceneModel(const std::vector<InxPhyGpuSceneActor> &actors,
                                             const std::vector<InxPhyGpuSceneJoint> &joints,
                                             const PhysicsColliderPairs &ignoredColliders, float contactDistance,
                                             InxPhyGpuWorldInitialState &initial)
{
    InxPhyGpuSceneModel result;
    std::vector<ModelBodyDefinition> bodies;
    std::vector<ModelGeometryDefinition> geometries;
    std::vector<InxPhyGpuCollisionGeometry> collision;
    GeometryCache cache;
    std::vector<uint32_t> firstGeometry;
    firstGeometry.reserve(actors.size() + 1);
    bodies.reserve(actors.size());
    for (uint32_t index = 0; index < actors.size(); ++index) {
        firstGeometry.push_back(static_cast<uint32_t>(geometries.size()));
        const auto &actor = actors[index];
        const auto center = Vector(JPH::RVec3(actor.shape->GetCenterOfMass()));
        ModelBodyDefinition body{};
        body.pose = Pose(actor.position, actor.rotation);
        body.inertiaPose.position = Point(center);
        body.kinematic = actor.kinematic;
        body.editableStatic = !actor.mass && !actor.kinematic;
        if (actor.mass) {
            const auto &mass = *actor.mass;
            body.inertiaPose = Pose(center, Rotation(mass.axes));
            body.principalInertia = {1.0f / mass.inverse.GetX(), 1.0f / mass.inverse.GetY(),
                                     1.0f / mass.inverse.GetZ()};
            body.mass = mass.mass;
            body.gravityCompensation = 1.0f - actor.gravityFactor;
            body.joints.push_back({ModelJointType::Free});
        }
        bodies.push_back(std::move(body));

        const auto leaves = CollectPhysicsShapeLeaves(*actor.shape, static_cast<uint32_t>(actor.colliders.size()));
        for (const auto &[leaf, member] : leaves) {
            const auto &surface = actor.colliders[member];
            auto &shape = collision.emplace_back();
            const auto kind = CookGeometry(leaf, shape, cache);
            shape.material.parameters[1] = surface.trigger ? 0.0f : 0.5f * contactDistance;
            shape.material.friction[0] = surface.friction;
            shape.material.extra[2] = surface.bounciness;
            shape.material.dimensions[2] = 1 + static_cast<int32_t>(surface.frictionCombine);
            shape.material.dimensions[3] = 1 + static_cast<int32_t>(surface.bounceCombine);
            shape.trigger = surface.trigger;
            shape.subShape = leaf.mSubShapeIDCreator.GetID().GetValue();
            const auto localRotation = Rotation(leaf.mShapeRotation);
            auto rotation = localRotation;
            if (kind == Capsule || kind == Cylinder) {
                // Jolt axial primitives run along +Y. inxphygpu primitives run along +Z.
                constexpr float halfRoot = 0.7071067811865475f;
                rotation *= glm::quat(halfRoot, -halfRoot, 0.0f, 0.0f);
            }
            const auto offset = Vector(leaf.mShapePositionCOM);
            geometries.push_back(
                {index, kind, 1u << surface.layer, surface.collisionMask, Pose(center + offset, rotation)});
            result.geometries.push_back({surface, shape.subShape, member, leaf.mShape, offset, localRotation});
        }
    }
    firstGeometry.push_back(static_cast<uint32_t>(geometries.size()));
    result.model = BuildInxPhyGpuModel(bodies, geometries);
    BindSceneJoints(result, actors, joints);
    std::set<std::pair<uint32_t, uint32_t>> ignored;
    for (const auto &joint : joints) {
        if (joint.enableCollision || joint.connectedActor == NoModelIndex)
            continue;
        for (uint32_t first = firstGeometry[joint.ownerActor]; first < firstGeometry[joint.ownerActor + 1]; ++first)
            for (uint32_t second = firstGeometry[joint.connectedActor];
                 second < firstGeometry[joint.connectedActor + 1]; ++second)
                ignored.emplace(std::minmax(first, second));
    }
    if (!ignoredColliders.empty()) {
        using ColliderKey = std::pair<uint64_t, uint64_t>;
        std::map<ColliderKey, std::vector<uint32_t>> geometryByCollider;
        for (uint32_t row = 0; row < result.geometries.size(); ++row) {
            const auto &collider = result.geometries[row].collider;
            geometryByCollider[{collider.componentId, collider.generation}].push_back(row);
        }
        for (const auto &[firstId, firstGeneration, secondId, secondGeneration] : ignoredColliders) {
            const auto first = geometryByCollider.find({firstId, firstGeneration});
            const auto second = geometryByCollider.find({secondId, secondGeneration});
            if (first == geometryByCollider.end() || second == geometryByCollider.end())
                continue;
            for (const auto a : first->second)
                for (const auto b : second->second)
                    ignored.emplace(std::minmax(a, b));
        }
    }
    std::vector<InxPhyGpuCollisionPair> pairs;
    pairs.reserve(ignored.size());
    for (const auto &[a, b] : ignored)
        pairs.push_back({a, b, {}, -1, true});
    result.collision = BuildInxPhyGpuCollisionModel(result.model, collision, std::move(pairs));
    result.bodies.reserve(actors.size());
    initial = std::move(result.model.initial);
    initial.velocities.resize(result.model.dofs.size());
    auto &motion = result.model.sceneBodyMotion;
    auto &continuous = result.model.sceneContinuousCollision;
    if (std::any_of(actors.begin(), actors.end(),
                    [](const auto &actor) { return actor.mass && actor.collisionDetectionMode != 0; }))
        continuous.resize(result.model.bodies.size(), {NoModelIndex, NoModelIndex, 0, 0});
    if (std::any_of(actors.begin(), actors.end(), [](const auto &actor) {
            return (actor.mass || actor.kinematic) && (actor.motion.HasSettings() || actor.frozenAxes);
        }))
        motion.resize(result.model.bodies.size());
    const auto clampSpeed = [](glm::vec3 speed, float cap) {
        const auto squared = glm::dot(speed, speed);
        return squared > cap * cap ? speed * (cap / std::sqrt(squared)) : speed;
    };
    for (size_t index = 0; index < actors.size(); ++index) {
        const auto &actor = actors[index];
        const auto row = result.model.bodyRows[index];
        auto &body = result.model.bodies[row];
        // Independent scene bodies take their world poses from qpos or a driven pose row.
        body.pose = {};
        body.subtree[3] = actor.frozenAxes;
        if (actor.mass) {
            const auto bounds = actor.shape->GetLocalBounds();
            body.subtreeMass[2] = (bounds.GetCenter().Abs() + bounds.GetExtent()).Length();
        }
        const uint32_t firstJoint = body.hierarchy[1];
        const uint32_t qpos = firstJoint == NoModelIndex ? NoModelIndex : result.model.joints[firstJoint].indices[1];
        const uint32_t qvel = body.dofs[0];
        if (!continuous.empty()) {
            const float radius = actor.shape->GetInnerRadius();
            uint32_t radiusBits;
            std::memcpy(&radiusBits, &radius, sizeof(radiusBits));
            continuous[row] = {qpos, qvel, actor.mass ? actor.collisionDetectionMode : 0u, radiusBits};
        }
        result.bodies.push_back({actor.objectId, row, qpos, qvel, static_cast<uint32_t>(actor.colliders.size())});
        if (!motion.empty())
            motion[row] = actor.motion;
        if (qvel == NoModelIndex &&
            (!actor.kinematic || (actor.linearVelocity == glm::vec3(0.0f) && actor.angularVelocity == glm::vec3(0.0f))))
            continue;
        const auto center = actor.rotation * Vector(JPH::RVec3(actor.shape->GetCenterOfMass()));
        auto spin = actor.angularVelocity;
        auto speed = actor.linearVelocity;
        for (uint32_t axis = 0; axis < 3; ++axis) {
            if (actor.frozenAxes & (1u << axis))
                speed[axis] = 0.0f;
            if (actor.frozenAxes & (8u << axis))
                spin[axis] = 0.0f;
        }
        spin = clampSpeed(spin, actor.motion.maxAngularVelocity);
        speed = clampSpeed(speed, actor.motion.maxLinearVelocity);
        if (actor.kinematic) {
            auto &prescribed = initial.kinematicMotion;
            if (prescribed.empty())
                prescribed.resize(initial.kinematicPoses.size() + initial.staticPoses.size());
            prescribed[body.hierarchy[3]] = {ModelVector{speed.x, speed.y, speed.z, 1.0f}, Point(spin),
                                             Point(actor.position + center)};
            continue;
        }
        const auto linear = speed - glm::cross(spin, center);
        const auto angular = glm::inverse(actor.rotation) * spin;
        for (uint32_t axis = 0; axis < 3; ++axis) {
            initial.velocities[qvel + axis] = linear[axis];
            initial.velocities[qvel + axis + 3] = angular[axis];
        }
    }
    return result;
}

namespace
{
template <size_t Words, class Row>
bool SameModelRows(const std::vector<Row> &first, const std::vector<Row> &second)
{
    static_assert(std::is_trivially_copyable_v<Row> && sizeof(Row) == Words * sizeof(ModelWords));
    return first.size() == second.size() &&
           (first.empty() || std::memcmp(first.data(), second.data(), first.size() * sizeof(Row)) == 0);
}

auto JointFrameFields(const InxPhyGpuSceneJointFrame &frame)
{
    return std::tie(frame.anchor, frame.orientation, frame.bindScale, frame.localAnchor);
}
} // namespace

bool InxPhyGpuSceneModel::Matches(const InxPhyGpuSceneModel &other) const
{
    const auto &a = model;
    const auto &b = other.model;
    const auto &ma = a.massFactors;
    const auto &mb = b.massFactors;
    if (a.dimensions.state != b.dimensions.state || a.dimensions.layout != b.dimensions.layout ||
        !SameModelRows<9>(a.bodies, b.bodies) || !SameModelRows<3>(a.joints, b.joints) ||
        !SameModelRows<3>(a.geometries, b.geometries) || !SameModelRows<2>(a.dofs, b.dofs) ||
        std::tie(a.bodyRows, a.branches, a.massAdjacency, a.sceneContinuousCollision, a.sceneJoints,
                 a.initialSceneJointParameters) !=
            std::tie(b.bodyRows, b.branches, b.massAdjacency, b.sceneContinuousCollision, b.sceneJoints,
                     b.initialSceneJointParameters) ||
        std::tie(ma.layout, ma.smallBlocks, ma.tiledBlocks, ma.tileElements, ma.sparseBlockCount, ma.sparseTopology) !=
            std::tie(mb.layout, mb.smallBlocks, mb.tiledBlocks, mb.tileElements, mb.sparseBlockCount, mb.sparseTopology) ||
        !SameModelRows<1>(a.sceneBodyMotion, b.sceneBodyMotion))
        return false;
    const auto &ca = collision;
    const auto &cb = other.collision;
    if (!SameModelRows<4>(ca.bounds, cb.bounds) || !SameModelRows<2>(ca.shapes, cb.shapes) ||
        !SameModelRows<6>(ca.materials, cb.materials) ||
        std::tie(ca.pairRules, ca.rayGeometry, ca.convexData, ca.filterConnectedBodies, ca.convexPairs,
                 ca.heightfields, ca.triangleMeshes, ca.hasCandidatePairs) !=
            std::tie(cb.pairRules, cb.rayGeometry, cb.convexData, cb.filterConnectedBodies, cb.convexPairs,
                     cb.heightfields, cb.triangleMeshes, cb.hasCandidatePairs))
        return false;
    return std::equal(bodies.begin(), bodies.end(), other.bodies.begin(), other.bodies.end(),
                      [](const auto &x, const auto &y) {
                          return std::tie(x.bodyRow, x.position, x.velocity, x.surfaceCount) ==
                                 std::tie(y.bodyRow, y.position, y.velocity, y.surfaceCount);
                      }) &&
           std::equal(geometries.begin(), geometries.end(), other.geometries.begin(), other.geometries.end(),
                      [](const auto &x, const auto &y) {
                          return std::tie(x.subShape, x.surface, x.centerOfMassOffset, x.localRotation) ==
                                     std::tie(y.subShape, y.surface, y.centerOfMassOffset, y.localRotation) &&
                                 x.shape->GetSubType() == y.shape->GetSubType();
                      }) &&
           std::equal(jointBindings.begin(), jointBindings.end(), other.jointBindings.begin(), other.jointBindings.end(),
                      [](const auto &x, const auto &y) {
                          return std::tie(x.row, x.kind, x.autoDistance, x.parameterOffset, x.dynamicEndpoints,
                                          x.poseTargetOffset, x.reference.distance) ==
                                     std::tie(y.row, y.kind, y.autoDistance, y.parameterOffset, y.dynamicEndpoints,
                                              y.poseTargetOffset, y.reference.distance) &&
                                 JointFrameFields(x.reference.owner) == JointFrameFields(y.reference.owner) &&
                                 JointFrameFields(x.reference.connected) == JointFrameFields(y.reference.connected);
                      });
}
} // namespace infernux::physics::inxphygpu
