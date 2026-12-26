// SPDX-FileCopyrightText: 2026 Infernux contributors
// SPDX-License-Identifier: Apache-2.0

#include "convex_sweep.slang"
#include "ccd_angular_cast.slang"
#include "collision_pair_rules.slang"
#include "contact_publish.slang"
#include "contact_report_layout.slang"
#include "prescribed_motion.slang"
#include "ray_bvh_layout.slang"
#include "scene_motion.slang"
#include "fixed_world_selection.slang"
#include "integrate_position.slang"
#include "joint_kinematics.slang"
#include "scene_ccd_response.slang"
#include "collision_bounds.slang"

static const uint CcdLanes = 64u;
static const uint CcdLinearGroups = INX_CCD_LINEAR_GROUPS;
static const uint CcdAngularGroups = INX_CCD_ANGULAR_GROUPS;
static const uint CcdMaxBouncedBodies = INX_CCD_MAX_BOUNCED_BODIES;
static const float CcdSolved = 1.0, CcdSkipped = 2.0, CcdExhausted = 3.0, CcdUnresolved = 4.0;

struct SweepMotion
{
    float4 center; // World COM. w marks a pose corrected by CCD for publication.
    float4 rotation;
    float4 linear;
    float4 angular;
};

[[vk::binding(9, 0)]] StructuredBuffer<BodyModel> ccdBodies;
// Settings, model dimensions, table offsets, world and material strides, then the body rows.
// Body rows hold free qpos, free qvel or the last reduced DOF, mode and radius.
[[vk::binding(10, 0)]] StructuredBuffer<uint4> ccdTable;
[[vk::binding(11, 0)]] RWStructuredBuffer<float> ccdPositions;
[[vk::binding(12, 0)]] RWStructuredBuffer<float> ccdVelocities;
[[vk::binding(13, 0)]] StructuredBuffer<Pose> ccdStart;
[[vk::binding(14, 0)]] RWStructuredBuffer<SweepMotion> ccdMotion;
[[vk::binding(15, 0)]] RWStructuredBuffer<ContactReport> ccdReports;
[[vk::binding(16, 0)]] RWStructuredBuffer<uint> ccdContactStatus;
[[vk::binding(17, 0)]] StructuredBuffer<GeomModel> ccdGeoms;
[[vk::binding(18, 0)]] StructuredBuffer<PrescribedMotion> ccdPrescribed;
[[vk::binding(19, 0)]] StructuredBuffer<uint4> ccdRules;
[[vk::binding(20, 0)]] StructuredBuffer<uint4> ccdGeometry;
[[vk::binding(21, 0)]] RWStructuredBuffer<uint4> ccdScratch;
[[vk::binding(22, 0)]] RWStructuredBuffer<uint> ccdHorizon;
[[vk::binding(23, 0)]] RWStructuredBuffer<SceneBodyActivity> ccdActivity;
[[vk::binding(24, 0)]] StructuredBuffer<uint> ccdFixedSteps;
[[vk::binding(25, 0)]] StructuredBuffer<float> ccdTimeSteps;
[[vk::binding(26, 0)]] StructuredBuffer<uint4> ccdJointState;
[[vk::binding(27, 0)]] StructuredBuffer<LocalBound> ccdLocalBounds;
[[vk::binding(28, 0)]] StructuredBuffer<RayBvhBounds> ccdBvhBounds;
[[vk::binding(30, 0)]] RWStructuredBuffer<float> ccdWork;

// Per world: control {active, impact, bouncedCount, selection}, remaining
// duration, three selected-hit records, sixteen packed bounced-ID rows, and
// five records for the contact and axis data, and the two impact-tree DOF ranges.
uint ccdStateOffset(uint world)
{
    return world * INX_CCD_STATE_ROWS(ccdTable[0].x);
}
static const uint CcdSupportCount = INX_CCD_MAX_ROUNDS;
static const uint CcdPointFrictionRow = 5u + INX_CCD_BOUNCED_ROWS;
static const uint CcdNormalImpulseRow = CcdPointFrictionRow + 1u;
static const uint CcdIncomingPhaseRow = CcdPointFrictionRow + 2u;
static const uint CcdAxisTargetRow = CcdPointFrictionRow + 3u;
static const uint CcdDeliveredLimitRow = CcdPointFrictionRow + 4u;
static const uint CcdImpactTreeDofsRow = CcdPointFrictionRow + 5u;
static const uint CcdLinearHitsRow = CcdPointFrictionRow + 6u;
static const uint CcdAngularHitsRow = CcdLinearHitsRow + 3u * CcdLinearGroups;
static const uint CcdNormalAxis = 1u, CcdFrictionAxis = 2u;
[[vk::binding(33, 0)]] RWStructuredBuffer<uint4> ccdContinuation;
// Four scalar words per round in alternating argument banks. A response binds
// only the opposite bank as storage, never its current indirect-read buffer.
[[vk::binding(34, 0)]] RWStructuredBuffer<Atomic<uint>> ccdRoundGrid;
[[vk::binding(35, 0)]] RWStructuredBuffer<Atomic<uint>> ccdOddRoundGrid;
[[vk::binding(36, 0)]] RWStructuredBuffer<float> ccdPreviousAcceleration;

static const uint CcdCompactSourceCap = 192u;
static const uint CcdSourceSkipStaticBvhBit = 0x80000000u;
groupshared ShapeCastHit ccdHits[CcdLanes];
groupshared uint4 ccdContinuationControl;
groupshared uint ccdBouncedBodies[CcdMaxBouncedBodies];
groupshared uint ccdBouncedCount;
groupshared float ccdBouncedSpeedScan[CcdLanes];
groupshared float ccdMaxBouncedSpeed;
groupshared uint ccdActiveSources[CcdCompactSourceCap];
groupshared Atomic<uint> ccdActiveSourceCount;
static const uint CcdScreenWidth = 64u;

struct CcdTargetSpeeds
{
    float staticOrContinuousDynamic;
    float2 speed;
    uint2 body;
};

groupshared CcdTargetSpeeds ccdTargetSpeedScan[CcdScreenWidth];
groupshared Atomic<uint> ccdWorldHasActiveSource;

void syncSweepMotion()
{
    __target_switch
    {
    case wgsl: __intrinsic_asm "storageBarrier()";
    default: DeviceMemoryBarrierWithGroupSync();
    }
}

float4 inverseRotation(float4 rotation)
{
    return float4(rotation.x, -rotation.yzw);
}

uint4 ccdBodyRow(uint index)
{
    return ccdTable[5u + index];
}

ModelDimensions ccdDimensions()
{
    return {ccdTable[1], ccdTable[2]};
}

uint ccdSweepAt(uint index)
{
    return rayIndexAt(ccdTable, ccdTable[3].y, index);
}

bool isCcdReduced(uint4 row)
{
    return row.x == NoIndex && row.y != NoIndex;
}

[shader("compute")]
[numthreads(64, 1, 1)]
void prepare_scene_ccd(uint3 id : SV_DispatchThreadID)
{
    const ModelDimensions size = ccdDimensions();
    if (id.x >= size.state.z)
        return;
    const uint index = id.y * size.state.z + id.x;
    const BodyModel body = worldBody(ccdBodies, id.y, id.x);
    const Pose old = ccdStart[index];
    const float dt = ccdTimeSteps[id.y];
    SweepMotion motion = {float4(old.position.xyz + rotateVector(body.inertialPosition.xyz, old.rotation), 0.0),
                          old.rotation, float4(0.0), float4(0.0)};
    const uint4 row = ccdBodyRow(id.x);
    if (row.x != NoIndex)
    {
        const uint p = id.y * size.state.x + row.x;
        const uint v = id.y * size.state.y + row.y;
        const float4 endRotation =
            float4(ccdPositions[p + 3], ccdPositions[p + 4], ccdPositions[p + 5], ccdPositions[p + 6]);
        motion.angular.xyz =
            rotateVector(float3(ccdVelocities[v + 3], ccdVelocities[v + 4], ccdVelocities[v + 5]), motion.rotation);
        const float3 end = float3(ccdPositions[p], ccdPositions[p + 1], ccdPositions[p + 2]) +
                           rotateVector(body.inertialPosition.xyz, endRotation);
        motion.linear.xyz = (end - motion.center.xyz) / dt;
    }
    else
    {
        const uint support = prescribedRow(body, size.layout.y);
        if (support != NoIndex)
        {
            const PrescribedMotion drive = ccdPrescribed[id.y * prescribedStride(size, ccdBodies[0]) + support];
            if (drive.step == ccdFixedSteps[id.y] + 1u)
            {
                // The command phase already placed this body at the substep end.
                // Sweep over its commanded translation with the new orientation.
                motion.center.xyz = drive.center - dt * drive.linear.xyz;
                motion.linear = drive.linear;
                motion.angular.xyz = drive.angular.xyz;
            }
        }
    }
    if (id.x == 0)
    {
        motion.center.w = !fixedWorldEnabled(id.y) || ccdContactStatus[id.y] != 0u ? CcdSkipped : 0.0;
        motion.linear.w = dt;
    }
    ccdMotion[index] = motion;
}

void advanceCcdBody(uint index, uint4 row, float duration)
{
    SweepMotion motion = ccdMotion[index];
    motion.center.xyz += motion.linear.xyz * duration;
    if (row.x != NoIndex)
    {
        const float3 spin = rotateVector(motion.angular.xyz, inverseRotation(motion.rotation));
        motion.rotation = integrateQuat(motion.rotation, spin, duration);
    }
    ccdMotion[index] = motion;
}

CartesianFrame sweepFrame(uint world, uint geometry, SweepMotion motion)
{
    const GeomModel shape = ccdGeoms[geometry];
    const float3 offset = shape.position.xyz - worldBody(ccdBodies, world, shape.indices.x).inertialPosition.xyz;
    return cartesianFrame(motion.center.xyz + rotateVector(offset, motion.rotation),
                          mulQuat(motion.rotation, shape.rotation));
}

float3 pointVelocity(SweepMotion motion, float3 arm)
{
    return motion.linear.xyz + cross(motion.angular.xyz, arm);
}

uint ccdWorkBase(ModelDimensions size, uint world)
{
    return world * (size.state.x + 10u * size.state.y);
}

CcdReducedLayout ccdReducedLayout(ModelDimensions size, uint world)
{
    const uint velocity = ccdWorkBase(size, world) + size.state.x;
    const uint count = size.state.y;
    return {ccdTable[3].w, velocity + 2u * count, velocity, velocity + count};
}

JointModel ccdJoint(uint row)
{
    const uint index = ccdTable[3].z + 3u * row;
    return {ccdTable[index], asfloat(ccdTable[index + 1u]), asfloat(ccdTable[index + 2u])};
}

float3 ccdReadVector(uint index)
{
    return float3(ccdWork[index], ccdWork[index + 1u], ccdWork[index + 2u]);
}

float4 ccdReadQuat(uint index)
{
    return float4(ccdWork[index], ccdWork[index + 1u], ccdWork[index + 2u], ccdWork[index + 3u]);
}

void ccdWriteTwist(inout SpatialMotion velocity, CcdReducedLayout layout, uint dof,
                   float3 angular, float3 linear)
{
    const uint index = layout.twists + 8u * dof;
    for (uint axis = 0; axis < 3; ++axis)
    {
        ccdWork[index + axis] = angular[axis];
        ccdWork[index + 4u + axis] = linear[axis];
    }
    const float speed = ccdWork[layout.qvel + dof];
    velocity.angular.xyz += angular * speed;
    velocity.linear.xyz += linear * speed;
}

void ccdWriteRotation(inout SpatialMotion velocity, CcdReducedLayout layout, uint dof,
                      float4 rotation, float3 rootMinusAnchor)
{
    for (uint axis = 0; axis < 3; ++axis)
    {
        float3 localAxis = float3(0.0);
        localAxis[axis] = 1.0;
        const float3 angular = rotateVector(localAxis, rotation);
        ccdWriteTwist(velocity, layout, dof + axis, angular, cross(angular, rootMinusAnchor));
    }
}

#if defined(INX_SHADER_TARGET_WGSL) || defined(INX_OUTLINE_SOLVER_HELPERS)
#define INX_CCD_WGSL_NOINLINE [noinline]
#else
#define INX_CCD_WGSL_NOINLINE
#endif

// Model rows are parent-first. Each twist is measured about the same root COM
// for a chain so the point Jacobian can merge the two endpoint ancestries.
INX_CCD_WGSL_NOINLINE
void ccdUpdateReducedMotion(ModelDimensions size, uint world)
{
    const uint base = world * size.state.z;
    const uint coordinates = ccdWorkBase(size, world);
    const CcdReducedLayout layout = ccdReducedLayout(size, world);
    for (uint row = 1; row < size.state.z; ++row)
    {
        const BodyModel body = worldBody(ccdBodies, world, row);
        const uint parent = body.hierarchy.x;
        if (parent == 0u && !isCcdReduced(ccdBodyRow(row)))
            continue;
        const uint index = base + row;
        const uint root = body.subtree.x;
        SweepMotion motion = ccdMotion[index];
        Pose pose;
        SpatialMotion velocity;
        if (parent == 0u)
        {
            const JointModel joint = ccdJoint(body.hierarchy.y);
            const uint pos = coordinates + joint.indices.y;
            const uint dof = joint.indices.z;
            pose = {float4(ccdReadVector(pos), 0.0), normalize(ccdReadQuat(pos + 3u))};
            const float3 offset = rotateVector(body.inertialPosition.xyz, pose.rotation);
            motion.center.xyz = pose.position.xyz + offset;
            velocity = spatial(float3(0.0), float3(0.0));
            for (uint axis = 0; axis < 3; ++axis)
            {
                float3 direction = float3(0.0);
                direction[axis] = 1.0;
                ccdWriteTwist(velocity, layout, dof + axis, float3(0.0), direction);
            }
            ccdWriteRotation(velocity, layout, dof + 3u, pose.rotation, offset);
        }
        else
        {
            const SweepMotion above = ccdMotion[base + parent];
            const float3 rootCenter = ccdMotion[base + root].center.xyz;
            const BodyModel parentBody = worldBody(ccdBodies, world, parent);
            const float3 local = body.position.xyz - parentBody.inertialPosition.xyz;
            pose = {float4(above.center.xyz + rotateVector(local, above.rotation), 0.0),
                    mulQuat(above.rotation, body.rotation)};
            velocity = spatial(above.angular.xyz, pointVelocity(above, rootCenter - above.center.xyz));
            for (uint localJoint = 0; localJoint < body.hierarchy.z; ++localJoint)
            {
                const JointModel joint = ccdJoint(body.hierarchy.y + localJoint);
                const uint type = joint.indices.x;
                const uint pos = coordinates + joint.indices.y;
                const uint dof = joint.indices.z;
                const JointPose frame = worldJointFrame(pose, joint);
                float4 value = float4(ccdWork[pos], 0.0, 0.0, 0.0);
                if (type == JointBall)
                    value = ccdReadQuat(pos);
                applyJointCoordinates(pose, joint, frame, value);
                const float3 axis = frame.axis.xyz;
                const float3 arm = rootCenter - frame.anchor.xyz;
                if (type == JointBall)
                    ccdWriteRotation(velocity, layout, dof, pose.rotation, arm);
                else if (type == JointSlide)
                    ccdWriteTwist(velocity, layout, dof, float3(0.0), axis);
                else
                    ccdWriteTwist(velocity, layout, dof, axis, cross(axis, arm));
            }
            pose.rotation = normalize(pose.rotation);
            motion.center.xyz = pose.position.xyz + rotateVector(body.inertialPosition.xyz, pose.rotation);
            velocity.linear.xyz += cross(velocity.angular.xyz, motion.center.xyz - rootCenter);
            motion.angular.w = parentBody.hierarchy.x == 0u && parentBody.dofs.y == 0u &&
                               body.subtree.y == 1u && body.hierarchy.z == 1u &&
                               ccdJoint(body.hierarchy.y).indices.x == JointHinge &&
                               all(above.linear.xyz == 0.0) && all(above.angular.xyz == 0.0) ? 1.0 : 0.0;
        }
        motion.rotation = pose.rotation;
        motion.linear.xyz = velocity.linear.xyz;
        motion.angular.xyz = velocity.angular.xyz;
        ccdMotion[index] = motion;
    }
}

INX_CCD_WGSL_NOINLINE
void ccdAdvanceReducedCoordinates(ModelDimensions size, uint world, float duration)
{
    const uint coordinates = ccdWorkBase(size, world);
    const uint velocity = coordinates + size.state.x;
    for (uint row = 0; row < size.state.w; ++row)
    {
        const JointModel joint = ccdJoint(row);
        if (!isCcdReduced(ccdBodyRow(joint.indices.w)))
            continue;
        const uint type = joint.indices.x;
        const uint first = velocity + joint.indices.z;
        float3 linear = float3(0.0), angular = float3(0.0);
        if (type == JointFree)
        {
            linear = ccdReadVector(first);
            angular = ccdReadVector(first + 3u);
        }
        else if (type == JointBall)
            angular = ccdReadVector(first);
        else
            linear.x = ccdWork[first];
        integrateJointPosition(type, coordinates + joint.indices.y, linear, angular, duration, ccdWork, ccdWork);
    }
}

[shader("compute")]
[numthreads(64, 1, 1)]
void capture_scene_ccd_coordinates(uint3 id : SV_DispatchThreadID)
{
    const ModelDimensions size = ccdDimensions();
    if (id.x < size.state.x)
        ccdWork[ccdWorkBase(size, id.y) + id.x] = ccdPositions[id.y * size.state.x + id.x];
}

[shader("compute")]
[numthreads(64, 1, 1)]
void prepare_reduced_scene_ccd(uint lane : SV_GroupIndex, uint3 group : SV_GroupID)
{
    const ModelDimensions size = ccdDimensions();
    const uint velocity = ccdWorkBase(size, group.y) + size.state.x;
    for (uint row = lane; row < size.state.y; row += 64u)
        ccdWork[velocity + row] = ccdVelocities[group.y * size.state.y + row];
    syncSweepMotion();
    if (lane == 0u)
        ccdUpdateReducedMotion(size, group.y);
}

float3 impactPoint(uint world, ShapeCastHit hit, SweepMotion first, SweepMotion second, inout float3 normal)
{
    const CollisionShape a = shapes[hit.identity.x], b = shapes[hit.identity.y];
    // A rotating face can be closing at the cast witness and separating
    // at its centre. Resolve the impulse at the point tested by the sweep.
    if (a.type.x != GeomBox || b.type.x != GeomBox ||
        any(first.angular.xyz != 0.0) || any(second.angular.xyz != 0.0))
        return hit.point.xyz;
    const BoxManifold manifold = boxBoxContact(sweepFrame(world, hit.identity.x, first), a.size.xyz,
                                               sweepFrame(world, hit.identity.y, second), b.size.xyz, 2.0e-5);
    if (manifold.count == 0)
        return hit.point.xyz;
    normal = -manifold.normal;
    float3 point = float3(0.0);
    for (uint i = 0; i < manifold.count; ++i)
        point += manifold.points[i].xyz;
    return point / float(manifold.count);
}

CollisionPairRule ccdCollisionRule(uint world, uint first, uint second, uint4 one, uint4 two, bool filterParent)
{
    return collisionRuleWithJointState(world, ccdDimensions().layout.x, first, second, one, two,
                                       filterParent, ccdRules, ccdJointState);
}

bool ccdAngularEndpoint(uint4 row, SweepMotion motion)
{
    return motion.angular.w == 1.0 || row.x != NoIndex ||
           (row.y == NoIndex && all(motion.angular.xyz == 0.0));
}

float3 angularLocalPivot(BodyModel body, SweepMotion motion)
{
    return motion.angular.w == 1.0 ? ccdJoint(body.hierarchy.y).anchor.xyz : body.inertialPosition.xyz;
}

bool ccdSweepsArc(uint world, uint geometry, uint kind, uint4 row, SweepMotion motion, float stepDuration)
{
    if (!any(motion.angular.xyz != 0.0) || (motion.angular.w != 1.0 && row.x == NoIndex))
        return false;
    const GeomModel shape = ccdGeoms[geometry];
    const BodyModel body = worldBody(ccdBodies, world, shape.indices.x);
    const float3 localPivot = angularLocalPivot(body, motion);
    // A sphere rotates into the same space only when centered on its pivot.
    if (kind == GeomSphere && all(shape.position.xyz == localPivot))
        return false;
    const LocalBound bounds = ccdLocalBounds[geometry];
    const float3 center = shape.position.xyz + rotateVector(bounds.center.xyz, shape.rotation);
    const float radius = length(center - localPivot) + length(bounds.halfExtent.xyz);
    return length(motion.angular.xyz) * radius * stepDuration > CastContactTolerance;
}

CcdAngularTrajectory angularTrajectory(uint world, uint geometry, SweepMotion motion)
{
    const GeomModel shape = ccdGeoms[geometry];
    const BodyModel body = worldBody(ccdBodies, world, shape.indices.x);
    const bool hinge = motion.angular.w == 1.0;
    const float3 localPivot = angularLocalPivot(body, motion);
    const float3 pivot = motion.center.xyz + rotateVector(localPivot - body.inertialPosition.xyz, motion.rotation);
    const LocalBound bounds = ccdLocalBounds[geometry];
    const float3 center = shape.position.xyz + rotateVector(bounds.center.xyz, shape.rotation);
    const float radius = length(center - localPivot) + length(bounds.halfExtent.xyz);
    const bool spinningSphere = shapes[geometry].type.x == GeomSphere && all(center == localPivot);
    return {pivot, motion.rotation, hinge ? float3(0.0) : motion.linear.xyz,
            spinningSphere ? float3(0.0) : motion.angular.xyz, localPivot, radius};
}

bool testCcdCandidate<let Angular : bool>(
    uint world, uint base, uint4 settings, float duration,
    uint first, uint4 firstGeometry, uint a, uint4 source, SweepMotion motion,
    CartesianFrame movingFrame, ConvexGeometry moving, float3 extent, ConvexPolytope workspace,
    CcdAngularTrajectory trajectory, uint second, inout ShapeCastHit result)
{
    const uint4 secondGeometry = ccdGeoms[second].indices;
    const uint b = secondGeometry.x;
    if (a == b || (ccdRules[second].z & 2u) != 0)
        return false;
    const uint4 target = ccdBodyRow(b);
    const SweepMotion other = ccdMotion[base + b];
    if (target.y != NoIndex && max(source.z, target.z) < 2u &&
        motion.center.w == 0.0 && other.center.w == 0.0)
        return false;
    const float stepDuration = ccdMotion[base].linear.w;
    const float castThreshold = asfloat(settings.y) * asfloat(source.w);
    if (!Angular)
    {
        const float3 rel = motion.linear.xyz - other.linear.xyz;
        const float spd2 = dot(rel, rel);
        if (spd2 <= 1.0e-10 || spd2 * (stepDuration * stepDuration) < castThreshold * castThreshold ||
            (duration > 0.0 && spd2 * (duration * duration) <= CastContactTolerance * CastContactTolerance))
            return false;
    }
    const CollisionPairRule rule = ccdCollisionRule(
        world, first, second, firstGeometry, secondGeometry, (settings.w & INX_CCD_FILTER_CONNECTED) != 0u);
    if (rule.pair < -1 || rule.sensor >= 0)
        return false;
    const CollisionShape shape = shapes[second];
    const uint firstKind = moving.shape.type.x, secondKind = shape.type.x;
    const bool angularPair = firstKind >= GeomSphere && firstKind <= GeomMesh &&
                             secondKind >= GeomSphere && secondKind <= GeomMesh &&
                             ccdAngularEndpoint(source, motion) && ccdAngularEndpoint(target, other) &&
                             (ccdSweepsArc(world, first, firstKind, source, motion, stepDuration) ||
                              ccdSweepsArc(world, second, secondKind, target, other, stepDuration));
    if (angularPair != Angular)
        return false;
    const uint4 identity = uint4(first, second, NoIndex, NoIndex);
    if (Angular)
    {
        const CcdAngularTrajectory targetMotion = angularTrajectory(world, second, other);
        const float speedA = length(trajectory.angular);
        const float speedB = length(targetMotion.angular);
        const float relLin = length(trajectory.linear - targetMotion.linear);
        const float speed = relLin + speedA * trajectory.angularRadius + speedB * targetMotion.angularRadius;
        if (speed * stepDuration < castThreshold)
            return false;
        const float limit = min(duration, result.normalDistance.w);
        const LocalBound lbA = ccdLocalBounds[first];
        const LocalBound lbB = ccdLocalBounds[second];
        const GeomModel gmB = ccdGeoms[second];
        const float3 centerA0 = movingFrame.position.xyz + rotatePoint(movingFrame, lbA.center.xyz);
        const CartesianFrame frameB0 = sweepFrame(world, second, other);
        const float3 centerB0 = frameB0.position.xyz + rotatePoint(frameB0, lbB.center.xyz);
        const float maxReach = relLin * limit + min(2.0, speedA * limit) * trajectory.angularRadius +
                               min(2.0, speedB * limit) * targetMotion.angularRadius +
                               length(lbA.halfExtent.xyz) + length(lbB.halfExtent.xyz) + 2.0e-3;
        const float3 centerDelta = centerA0 - centerB0;
        if (dot(centerDelta, centerDelta) > maxReach * maxReach)
            return false;
        // The angular cast builds both rounded cores at each sample. The linear
        // cast's moving.shape has already had its convex radius removed.
        castCcdAngularPair(trajectory, ccdGeoms[first], shapes[first], targetMotion, gmB, shape,
                           duration, identity, ccdGeometry, result);
        // A partial angular cast still certifies an interval. Test the
        // other candidates against that interval before rejecting the step.
        return result.point.w != 0.0 && result.normalDistance.w == 0.0;
    }
    const float3 relative = motion.linear.xyz - other.linear.xyz;
    const float speed = length(relative);
    const float distance = speed * duration;
    if (speed <= 1.0e-5 || (duration > 0.0 && distance <= CastContactTolerance) ||
        speed * stepDuration < castThreshold)
        return false;
    const float3 direction = relative / speed;
    CartesianFrame frame = sweepFrame(world, second, other);
    frame.position.xyz -= movingFrame.position.xyz;
    if (secondKind != GeomPlane)
    {
        const float limit = min(duration, result.normalDistance.w);
        const LocalBound lbA = ccdLocalBounds[first];
        const LocalBound lbB = ccdLocalBounds[second];
        const float3 relCenter = frame.position.xyz + rotatePoint(frame, lbB.center.xyz) -
                                 rotatePoint(movingFrame, lbA.center.xyz);
        const float reach = length(lbA.halfExtent.xyz) + length(lbB.halfExtent.xyz) +
                            lbA.radii.y + lbB.radii.y + speed * limit + 2.0e-3;
        if (dot(relCenter, relCenter) > reach * reach)
            return false;
    }
    ShapeCastHit hit = {float4(0, 0, 0, result.normalDistance.w * speed), uint4(NoIndex), float4(0.0)};
    const RaySlabs ray = raySlabs(float3(0.0), direction);
    castSweptShape(moving, frame, shape, extent, ray, direction, 1.0e-5, identity, workspace,
                   ccdGeometry, ccdScratch, ccdHorizon, hit);
    if (hit.point.w != 0.0)
    {
        // Convex sweeps measure distance. Scene reductions compare times
        // across pairs with different relative speeds, including failures.
        hit.normalDistance.w = min(hit.normalDistance.w / speed, result.normalDistance.w);
        if (castPrecedes(hit, result))
            result = hit;
        return result.point.w != 0.0 && result.normalDistance.w == 0.0;
    }
    if (hit.identity.x == NoIndex)
        return false;
    const float travel = hit.normalDistance.w;
    const float time = travel / speed;
    hit.normalDistance.w = time;
    hit.point.xyz += movingFrame.position.xyz + other.linear.xyz * time;
    if (travel <= CastContactTolerance)
    {
        SweepMotion firstAtHit = motion, secondAtHit = other;
        firstAtHit.center.xyz += motion.linear.xyz * time;
        secondAtHit.center.xyz += other.linear.xyz * time;
        float3 normal = hit.normalDistance.xyz;
        const float3 point = impactPoint(world, hit, firstAtHit, secondAtHit, normal);
        const float3 incoming = pointVelocity(secondAtHit, point - secondAtHit.center.xyz) -
                                pointVelocity(firstAtHit, point - firstAtHit.center.xyz);
        const float closing = dot(incoming, normal);
        if (closing <= 0.0 || (duration > 0.0 && closing * duration <= CastContactTolerance))
            return false;
    }
    if (castPrecedes(hit, result))
        result = hit;
    return false;
}

void recordBouncedBody(uint base, uint bodyIdx)
{
    if (bodyIdx == 0 || ccdBodyRow(bodyIdx).y == NoIndex)
        return;
    ccdMotion[base + bodyIdx].center.w = 1.0;
    const uint n = ccdBouncedCount;
    for (uint i = 0; i < min(n, CcdMaxBouncedBodies); ++i)
        if (ccdBouncedBodies[i] == bodyIdx)
            return;
    if (n < CcdMaxBouncedBodies)
        ccdBouncedBodies[n] = bodyIdx;
    ccdBouncedCount = n + 1u;
}

struct CcdCandidateCursor
{
    uint plane;
    uint node;
    uint leaf, leafEnd;
    uint bounced, geometry, geometryEnd;
};

// Co-moving bodies have zero relative travel in a linear cast. Reject them
// before enumerating their shapes. Angular casts still need the full trajectory.
uint nextCcdCandidate<let Angular : bool>(inout CcdCandidateCursor cursor, uint body, uint geometryCount,
                                         uint base, float3 velocity, uint rayBase, uint4 bvh, uint nodeCount,
                                         uint boundsBase, uint bouncedCount, float3 low, float3 high)
{
    if (bouncedCount > CcdMaxBouncedBodies)
    {
        while (cursor.plane < geometryCount)
        {
            const uint target = cursor.plane++;
            if (Angular || any(ccdMotion[base + ccdGeoms[target].indices.x].linear.xyz != velocity))
                return target;
        }
        return NoIndex;
    }
    if (cursor.plane < bvh.w)
        return rayIndexAt(ccdTable, rayBase + bvh.z, cursor.plane++);
    if (cursor.leaf < cursor.leafEnd)
        return rayIndexAt(ccdTable, rayBase + bvh.y, cursor.leaf++);

    while (cursor.node < nodeCount)
    {
        const uint node = cursor.node;
        const uint4 links = ccdTable[rayBase + bvh.x + node];
        const RayBvhBounds bounds = ccdBvhBounds[boundsBase + node];
        const bool overlaps = all(low <= bounds.high.xyz) && all(high >= bounds.low.xyz);
        const bool leaf = (links.y & BvhLeaf) != 0;
        cursor.node = overlaps && !leaf ? links.x : links.z;
        if (overlaps && leaf)
        {
            cursor.leaf = links.x;
            cursor.leafEnd = links.x + (links.y & ~BvhLeaf);
            return rayIndexAt(ccdTable, rayBase + bvh.y, cursor.leaf++);
        }
    }

    while (cursor.geometry == cursor.geometryEnd && cursor.bounced < bouncedCount)
    {
        const uint candidate = ccdBouncedBodies[cursor.bounced++];
        if (candidate == body || (!Angular && all(ccdMotion[base + candidate].linear.xyz == velocity)))
            continue;
        const uint span = 1u + 2u * candidate;
        cursor.geometry = ccdSweepAt(span);
        cursor.geometryEnd = ccdSweepAt(span + 1u);
    }
    return cursor.geometry < cursor.geometryEnd ? cursor.geometry++ : NoIndex;
}

float ccdSourceGeometryMaxPointSpeed(uint world, uint geometry, SweepMotion motion)
{
    if (all(motion.linear.xyz == 0.0) && all(motion.angular.xyz == 0.0))
        return 0.0;
    const GeomModel shape = ccdGeoms[geometry];
    const BodyModel body = worldBody(ccdBodies, world, shape.indices.x);
    const float3 localPivot = angularLocalPivot(body, motion);
    const LocalBound bounds = ccdLocalBounds[geometry];
    const float3 center = shape.position.xyz + rotateVector(bounds.center.xyz, shape.rotation);
    const float radius = length(center - localPivot) + length(bounds.halfExtent.xyz);
    return length(motion.linear.xyz) + length(motion.angular.xyz) * radius;
}

bool classifyCcdActiveSource<let Angular : bool>(uint world, uint base, uint4 settings, float stepDuration,
                                                 float staticOrContDynSpeed, float maxBouncedSpeed,
                                                 uint bouncedCount, bool hasReduced, bool scanAll,
                                                 uint first, out bool skipStaticBvh)
{
    skipStaticBvh = false;
    const uint4 firstGeometry = ccdGeoms[first].indices;
    const uint a = firstGeometry.x;
    const uint4 source = ccdBodyRow(a);
    const SweepMotion motion = ccdMotion[base + a];
    if ((source.z == 0u && (source.y == NoIndex || motion.center.w == 0.0)) || (ccdRules[first].z & 2u) != 0)
        return false;
    const CollisionShape firstShape = shapes[first];
    if (Angular && (!ccdAngularEndpoint(source, motion) ||
                    firstShape.type.x < GeomSphere || firstShape.type.x > GeomMesh))
        return false;
    if (source.z == 1u && motion.center.w == 0.0)
    {
        const float castThreshold = asfloat(settings.y) * asfloat(source.w);
        const float selfSpeed = ccdSourceGeometryMaxPointSpeed(world, first, motion);
        if ((selfSpeed + staticOrContDynSpeed) * stepDuration < castThreshold)
        {
            if (bouncedCount == 0u ||
                (!hasReduced && !scanAll && (selfSpeed + maxBouncedSpeed) * stepDuration < castThreshold))
                return false;
            if (!scanAll)
                skipStaticBvh = true;
        }
        if (Angular && bouncedCount == 0u && staticOrContDynSpeed == 0.0 &&
            !ccdSweepsArc(world, first, firstShape.type.x, source, motion, stepDuration))
            return false;
    }
    return true;
}

void compactCcdActiveSources<let Angular : bool>(uint lane, uint world, float staticOrContDynSpeed,
                                                 float maxBouncedSpeed)
{
    if (lane == 0u)
        ccdActiveSourceCount.store(0u);
    GroupMemoryBarrierWithGroupSync();

    const ModelDimensions size = ccdDimensions();
    const uint base = world * size.state.z;
    const uint4 settings = ccdTable[0];
    const uint sourceCount = ccdSweepAt(0);
    const uint sourceOffset = 1u + 2u * size.state.z;
    const uint bouncedCount = ccdBouncedCount;
    const bool scanAll = bouncedCount > CcdMaxBouncedBodies;
    const float stepDuration = ccdMotion[base].linear.w;
    const bool hasReduced = ccdTable[3].z != 0u;

    uint span = 0u;
    uint srcIdx = lane;
    uint spanSize = scanAll ? size.layout.x : sourceCount;
    uint spanStart = 0u;
    while (true)
    {
        // Keep empty and already-consumed spans out of the expensive cast loop.
        // Each lane advances to its next geometry before the wave starts a new search.
        while (srcIdx >= spanSize && !scanAll && span < bouncedCount)
        {
            srcIdx -= spanSize;
            const uint body = ccdBouncedBodies[span++];
            const uint offset = 1u + 2u * body;
            spanStart = ccdSweepAt(offset);
            spanSize = ccdBodyRow(body).z == 0u ? ccdSweepAt(offset + 1u) - spanStart : 0u;
        }
        if (srcIdx >= spanSize)
            break;
        uint first = spanStart + srcIdx;
        if (!scanAll && span == 0u)
            first = ccdSweepAt(sourceOffset + srcIdx);
        srcIdx += CcdLanes;
        bool skipStaticBvh = false;
        if (!classifyCcdActiveSource<Angular>(world, base, settings, stepDuration, staticOrContDynSpeed,
                                              maxBouncedSpeed, bouncedCount, hasReduced, scanAll, first, skipStaticBvh))
            continue;
        const uint slot = ccdActiveSourceCount.add(1u);
        if (slot < CcdCompactSourceCap)
            ccdActiveSources[slot] = first | (skipStaticBvh ? CcdSourceSkipStaticBvhBit : 0u);
    }
    GroupMemoryBarrierWithGroupSync();
}

ShapeCastHit earliestLaneImpact<let Angular : bool>(uint world, uint globalLane, uint totalThreads,
                                                    float duration, float staticOrContDynSpeed,
                                                    float maxBouncedSpeed, ShapeCastHit result)
{
    const uint activeCount = ccdActiveSourceCount.load();
    if (activeCount == 0u)
        return result;

    const ModelDimensions size = ccdDimensions();
    const uint base = world * size.state.z;
    const uint4 settings = ccdTable[0];
    const ConvexPolytope workspace = Angular ? ConvexPolytope() : castWorkspace(world * totalThreads + globalLane);
    const uint sourceCount = ccdSweepAt(0);
    const uint sourceOffset = 1u + 2u * size.state.z;
    const uint rayBase = ccdTable[3].x;
    const uint4 bvhHeader = ccdTable[rayBase];
    const uint nodeCount = ccdTable[rayBase + 1u].x;
    const uint boundsBase = world * nodeCount;
    const uint bouncedCount = ccdBouncedCount;
    const float stepDuration = ccdMotion[base].linear.w;
    const bool hasReduced = ccdTable[3].z != 0u;

    // After an impact the changed dynamic bodies also sweep the remaining interval.
    // When active (unpruned) sources fit in shared memory, distribute all threads
    // across only the truly moving sources (up to all 2,048 threads on 1 spinning body).
    const bool scanAll = bouncedCount > CcdMaxBouncedBodies;
    const bool useCompacted = activeCount <= CcdCompactSourceCap;
    const uint approxSources =
        useCompacted ? activeCount : max(1u, scanAll ? size.layout.x : (sourceCount + bouncedCount));
    uint teamSize = 1u;
    while (teamSize < totalThreads && approxSources * (teamSize * 2u) <= totalThreads)
        teamSize *= 2u;
    const uint subLane = globalLane & (teamSize - 1u);
    const uint srcStride = totalThreads / teamSize;

    uint span = 0u;
    uint srcIdx = globalLane / teamSize;
    uint spanSize = useCompacted ? activeCount : (scanAll ? size.layout.x : sourceCount);
    uint spanStart = 0u;
    while (true)
    {
        uint first = 0u;
        bool skipStaticBvh = false;
        if (useCompacted)
        {
            if (srcIdx >= activeCount)
                break;
            const uint packed = ccdActiveSources[srcIdx];
            srcIdx += srcStride;
            first = packed & ~CcdSourceSkipStaticBvhBit;
            skipStaticBvh = (packed & CcdSourceSkipStaticBvhBit) != 0u;
        }
        else
        {
            // Keep empty and already-consumed spans out of the expensive cast loop.
            // Each lane advances to its next geometry before the wave starts a new search.
            while (srcIdx >= spanSize && !scanAll && span < bouncedCount)
            {
                srcIdx -= spanSize;
                const uint body = ccdBouncedBodies[span++];
                const uint offset = 1u + 2u * body;
                spanStart = ccdSweepAt(offset);
                spanSize = ccdBodyRow(body).z == 0u ? ccdSweepAt(offset + 1u) - spanStart : 0u;
            }
            if (srcIdx >= spanSize)
                break;
            first = spanStart + srcIdx;
            if (!scanAll && span == 0u)
                first = ccdSweepAt(sourceOffset + srcIdx);
            srcIdx += srcStride;
            if (!classifyCcdActiveSource<Angular>(world, base, settings, stepDuration, staticOrContDynSpeed,
                                                  maxBouncedSpeed, bouncedCount, hasReduced, scanAll, first,
                                                  skipStaticBvh))
                continue;
        }
        const uint4 firstGeometry = ccdGeoms[first].indices;
        const uint a = firstGeometry.x;
        const uint4 source = ccdBodyRow(a);
        const SweepMotion motion = ccdMotion[base + a];
        const CollisionShape firstShape = shapes[first];
        const CartesianFrame movingFrame = sweepFrame(world, first, motion);
        ConvexGeometry moving = queryConvexGeometry(movingFrame, firstShape);
        moving.frame.position.xyz = float3(0.0);
        float3 extent, sweepCenter = movingFrame.position.xyz, sweepVelocity = motion.linear.xyz;
        float angSpeedA = 0.0;
        CcdAngularTrajectory trajectory = {};
        if (Angular)
        {
            trajectory = angularTrajectory(world, first, motion);
            const LocalBound lbA = ccdLocalBounds[first];
            sweepCenter = movingFrame.position.xyz + rotatePoint(movingFrame, lbA.center.xyz);
            sweepVelocity = trajectory.linear;
            angSpeedA = length(trajectory.angular);
            extent = abs(frameAxis(movingFrame, 0)) * lbA.halfExtent.x +
                     abs(frameAxis(movingFrame, 1)) * lbA.halfExtent.y +
                     abs(frameAxis(movingFrame, 2)) * lbA.halfExtent.z;
        }
        else
        {
            float3 minimum, maximum;
            castBounds(moving, ccdGeometry, minimum, maximum);
            extent = max(abs(minimum), abs(maximum));
        }
        const float3 padExtent = extent + float3(2.0e-3);
        CcdCandidateCursor candidates = {};
        if (skipStaticBvh)
        {
            candidates.plane = bvhHeader.w;
            candidates.node = nodeCount;
        }
        // Let planes, BVH leaves and bodies moved by impacts share one cast call site.
        while (true)
        {
            const float maxTime = min(duration, result.normalDistance.w);
            const float3 qDisp = sweepVelocity * maxTime;
            const float3 dynExtent =
                Angular ? (padExtent + float3(min(2.0, angSpeedA * maxTime) * trajectory.angularRadius)) : padExtent;
            const float3 qLow = sweepCenter - dynExtent + min(float3(0.0), qDisp);
            const float3 qHigh = sweepCenter + dynExtent + max(float3(0.0), qDisp);
            const uint second = nextCcdCandidate<Angular>(candidates, a, size.layout.x, base, sweepVelocity,
                rayBase, bvhHeader, nodeCount, boundsBase, bouncedCount, qLow, qHigh);
            if (second == NoIndex)
                break;
            if (((second ^ (second >> 11u)) & (teamSize - 1u)) != subLane)
                continue;
            if (testCcdCandidate<Angular>(world, base, settings, duration, first,
                    firstGeometry, a, source, motion, movingFrame, moving, extent, workspace, trajectory, second, result))
                return result;
        }
    }
    return result;
}

float3 inverseSpin(BodyModel body, float4 rotation, float3 torque)
{
    const uint axes = body.subtree.w >> 3u;
    const float4 inertia = mulQuat(rotation, body.inertialRotation);
    const float3 local = rotateVector(projectSceneAxes(torque, axes), inverseRotation(inertia));
    return projectSceneAxes(rotateVector(local / body.inertiaMass.xyz, inertia), axes);
}

SpatialMotion impulseResponse(uint world, uint row, SweepMotion motion, float3 arm, float3 axis)
{
    if (ccdBodyRow(row).x == NoIndex)
        return spatial(float3(0.0), float3(0.0));
    const BodyModel body = worldBody(ccdBodies, world, row);
    return spatial(inverseSpin(body, motion.rotation, cross(arm, axis)),
                   projectSceneAxes(axis, body.subtree.w) / body.inertiaMass.w);
}

struct CcdImpulseResponse
{
    SpatialMotion a, b;
    float3 relative;
};

CcdImpulseResponse ccdImpulseResponse(uint world, uint2 bodies, float3 r1, float3 r2, float3 axis,
                                      SweepMotion first, SweepMotion second)
{
    const SpatialMotion a = impulseResponse(world, bodies.x, first, r1, axis);
    const SpatialMotion b = impulseResponse(world, bodies.y, second, r2, axis);
    return {a, b, a.linear.xyz + b.linear.xyz + cross(a.angular.xyz, r1) + cross(b.angular.xyz, r2)};
}

void applyCcdImpulse(CcdImpulseResponse response, float impulse, inout SweepMotion first, inout SweepMotion second)
{
    first.linear.xyz += response.a.linear.xyz * impulse;
    first.angular.xyz += response.a.angular.xyz * impulse;
    second.linear.xyz -= response.b.linear.xyz * impulse;
    second.angular.xyz -= response.b.angular.xyz * impulse;
}

CcdReducedPoint ccdPoint(uint base, uint row, SweepMotion motion, float3 point)
{
    const uint4 body = ccdBodyRow(row);
    if (!isCcdReduced(body))
        return {NoIndex, float3(0.0), pointVelocity(motion, point - motion.center.xyz)};
    const uint root = ccdBodies[row].subtree.x;
    const SweepMotion anchor = ccdMotion[base + root];
    const float3 driven = ccdBodyRow(root).y == NoIndex
        ? pointVelocity(anchor, point - anchor.center.xyz) : float3(0.0);
    return {body.y, anchor.center.xyz, driven};
}

#include "scene_ccd_toi_mass.slang"

void ccdMarkReducedTree(uint base, uint row)
{
    if (!isCcdReduced(ccdBodyRow(row)))
        return;
    const uint root = ccdBodies[row].subtree.x;
    const uint last = root + ccdBodies[root].subtree.y;
    ccdMotion[base + root].center.w = 1.0;
    for (uint child = root; child < last; ++child)
        recordBouncedBody(base, child);
}

float3 ccdNormalMotion(CcdImpulseResponse response, uint2 pair, uint body, float3 arm)
{
    if (body == pair.x)
        return response.a.linear.xyz + cross(response.a.angular.xyz, arm);
    if (body == pair.y)
        return -response.b.linear.xyz - cross(response.b.angular.xyz, arm);
    return float3(0.0);
}

// A light body trapped against a support can transfer the same impulse back
// and forth at zero elapsed time. If this hit is closing the last contact
// again, solve the two normal constraints together at their common pose.
float coupleCcdSupport<let Report : bool>(uint world, uint state, uint base, uint2 pair,
                                         CcdImpulseResponse response, float kn,
                                         inout SweepMotion first, inout SweepMotion second)
{
    const uint2 support = ccdContinuation[state + CcdAxisTargetRow].xy;
    const float4 last = asfloat(ccdContinuation[state + CcdNormalImpulseRow]);
    if (last.w <= 0.0 || (!any(pair == support.x) && !any(pair == support.y)))
        return 0.0;
    const float3 point = asfloat(ccdContinuation[state + CcdPointFrictionRow].xyz);
    SweepMotion a = ccdMotion[base + support.x], b = ccdMotion[base + support.y];
    if (support.x == pair.x) a = first;
    if (support.x == pair.y) a = second;
    if (support.y == pair.x) b = first;
    if (support.y == pair.y) b = second;
    const float3 ra = point - a.center.xyz, rb = point - b.center.xyz;
    const float closing = dot(pointVelocity(b, rb) - pointVelocity(a, ra), last.xyz);
    if (closing <= 0.0)
        return 0.0;
    const float crossMass = dot(ccdNormalMotion(response, pair, support.x, ra) -
                                ccdNormalMotion(response, pair, support.y, rb), last.xyz);
    if (crossMass >= 0.0)
        return 0.0;
    const CcdImpulseResponse p = ccdImpulseResponse(world, support, ra, rb, last.xyz, a, b);
    const float kp = dot(p.relative, last.xyz);
    // Eliminate the current normal row. Parallel redundant constraints
    // cannot define an independent support impulse.
    const float compliance = kp - crossMass * crossMass / kn;
    if (compliance <= 1.0e-6 * kp)
        return 0.0;
    const float reaction = closing / compliance;
    const float extra = -crossMass * reaction / kn;
    applyCcdImpulse(p, reaction, a, b);
    if (support.x == pair.x) first = a;
    else if (support.x == pair.y) second = a;
    else ccdMotion[base + support.x] = a;
    if (support.y == pair.x) first = b;
    else if (support.y == pair.y) second = b;
    else ccdMotion[base + support.y] = b;
    applyCcdImpulse(response, extra, first, second);
    if (Report)
    {
        const uint previous = world * (ccdTable[0].x + 1u) + ccdContinuation[state].y;
        ccdReports[previous].impulse.xyz -= reaction * last.xyz;
    }
    return extra;
}

// Lane zero owns the small normal system. A single contact uses the usual
// restitution/friction response, two use the exact pair solve above. With
// more supports, closing an earlier contact can repeatedly spend the sweep
// budget without advancing time (for example a mass pinning a pile of chips).
// Keep the local solve separate from the number of distinct TOI reports.
// Contacts on disjoint bodies have no coupling. Cache the nonzero lower
// triangle and apply each edge to both rows once per solver iteration.
groupshared uint2 ccdSupportEdges[INX_CCD_LOCAL_EDGES];
groupshared float ccdSupportMass[CcdSupportCount];
groupshared uint ccdSupportActive[CcdSupportCount];
groupshared float ccdSupportSpeed[CcdSupportCount];
groupshared float ccdSupportLambda[CcdSupportCount];
groupshared float ccdSupportDirection[CcdSupportCount];
groupshared float ccdSupportDelta[CcdSupportCount];

uint supportRow(uint state, uint index)
{
    return state + INX_CCD_HEADER_ROWS + 2u * index;
}

// A closed support translating with its neighbour remains closed until the
// next impact. Dropping that support would require a fresh sweep even when
// the pair's remaining travel is already below its linear cast threshold.
// Keep a contiguous suffix so history indices still identify their reports.
void advanceCcdSupports(uint state, uint base, float elapsed)
{
    if (elapsed == 0.0)
        return;
    const uint end = ccdContinuation[state].y;
    const uint count = ccdContinuation[state + 1u].y;
    for (uint i = 0u; i < count; ++i)
    {
        const uint row = supportRow(state, end - 1u - i);
        const uint4 p = ccdContinuation[row];
        const SweepMotion a = ccdMotion[base + p.w], b = ccdMotion[base + ccdContinuation[row + 1u].w];
        // The poses have already advanced. Bound the drift of both witnesses
        // relative to their mean translation, including angular travel. Tiny
        // nonzero spins must not erase the whole support chain at every TOI.
        const float3 mean = 0.5 * elapsed * (a.linear.xyz + b.linear.xyz);
        const float3 point = asfloat(p.xyz) + mean;
        const float3 gap = elapsed * (a.linear.xyz - b.linear.xyz);
        const float tolerance = CastContactTolerance / float(ccdTable[0].x);
        float drift = length(gap);
        if (any(a.angular.xyz != 0.0))
            drift += elapsed * length(cross(a.angular.xyz, point - a.center.xyz));
        if (any(b.angular.xyz != 0.0))
            drift += elapsed * length(cross(b.angular.xyz, point - b.center.xyz));
        if (drift > tolerance)
        {
            ccdContinuation[state + 1u].y = i;
            break;
        }
        ccdContinuation[row].xyz = asuint(point);
    }
}

float solveCcdSupports<let Report : bool>(uint world, uint state, uint base, uint2 pair,
                                         float3 point, float3 normal)
{
    const uint impact = ccdContinuation[state].y;
    const uint head = supportRow(state, impact);
    ccdContinuation[head] = uint4(asuint(point), pair.x);
    ccdContinuation[head + 1u] = uint4(asuint(normal), pair.y);
    const uint count = ccdContinuation[state + 1u].y + 1u;
    ccdContinuation[state + 1u].y = count;
    if (count < 3u)
        return 0.0;

    const uint start = impact + 1u - count;
    float closing = 0.0;
    for (uint i = 0u; i < count; ++i)
    {
        const uint row = supportRow(state, start + i);
        const uint4 p = ccdContinuation[row], n = ccdContinuation[row + 1u];
        const SweepMotion a = ccdMotion[base + p.w], b = ccdMotion[base + n.w];
        const float3 ra = asfloat(p.xyz) - a.center.xyz, rb = asfloat(p.xyz) - b.center.xyz;
        const float speed = dot(pointVelocity(b, rb) - pointVelocity(a, ra), asfloat(n.xyz));
        ccdSupportSpeed[i] = speed;
        ccdSupportLambda[i] = 0.0;
        closing = max(closing, speed);
    }
    if (closing <= 0.0)
        return 0.0;

    // Symmetric effective inverse mass J M^-1 J^T at the common pose.
    const uint spill = supportRow(state, ccdTable[0].x);
    uint edgeCount = 0u;
    for (uint i = 0u; i < count; ++i)
    {
        const uint row = supportRow(state, start + i);
        const uint4 p = ccdContinuation[row], n = ccdContinuation[row + 1u];
        const uint2 ids = uint2(p.w, n.w);
        const SweepMotion a = ccdMotion[base + ids.x], b = ccdMotion[base + ids.y];
        const CcdImpulseResponse response = ccdImpulseResponse(world, ids, asfloat(p.xyz) - a.center.xyz,
            asfloat(p.xyz) - b.center.xyz, asfloat(n.xyz), a, b);
        ccdSupportMass[i] = dot(response.relative, asfloat(n.xyz));
        ccdSupportActive[i] = i;
        for (uint j = 0u; j < i; ++j)
        {
            const uint other = supportRow(state, start + j);
            const uint4 q = ccdContinuation[other], m = ccdContinuation[other + 1u];
            if (all(ids != q.w) && all(ids != m.w))
                continue;
            const float3 armA = asfloat(q.xyz) - ccdMotion[base + q.w].center.xyz;
            const float3 armB = asfloat(q.xyz) - ccdMotion[base + m.w].center.xyz;
            const float coupling = dot(ccdNormalMotion(response, ids, q.w, armA) -
                                       ccdNormalMotion(response, ids, m.w, armB), asfloat(m.xyz));
            if (coupling == 0.0)
                continue;
            // Label coupled contacts before reusing the scratch space for
            // the active set. Parents always point towards an earlier row.
            uint left = i, right = j;
            while (ccdSupportActive[left] < left)
                left = ccdSupportActive[left];
            while (ccdSupportActive[right] < right)
                right = ccdSupportActive[right];
            ccdSupportActive[max(left, right)] = min(left, right);
            const uint2 edge = uint2((i << 16u) | j, asuint(coupling));
            if (edgeCount < INX_CCD_LOCAL_EDGES)
                ccdSupportEdges[edgeCount] = edge;
            else
            {
                const uint k = edgeCount - INX_CCD_LOCAL_EDGES;
                if ((k & 1u) == 0u)
                    ccdContinuation[spill + k / 2u] = uint4(edge, 0u, 0u);
                else
                    ccdContinuation[spill + k / 2u].zw = edge;
            }
            ++edgeCount;
        }
    }

    // Only the island containing the new impact received an impulse.
    // Including a resting pile elsewhere can force unrelated restarts and
    // clip the step with a vanishing multiplier from that pile.
    for (uint i = 0u; i < count; ++i)
        ccdSupportActive[i] = ccdSupportActive[ccdSupportActive[i]];
    const uint island = ccdSupportActive[count - 1u];
    for (uint i = 0u; i < count; ++i)
        if (ccdSupportActive[i] != island)
            ccdSupportMass[i] = 0.0;

    // Minimize the remaining kinetic energy subject to nonnegative extra
    // normal impulses. Diagonally scaled conjugate directions propagate
    // through heavy/light chains without hundreds of pairwise bounces.
    // Restart on a change of active set. Never add a second restitution kick.
    float previousNorm = 0.0;
    // Track membership per constraint, including supports above bit 31.
    [loop]
    for (uint pass = 0u; pass < 4u * count; ++pass)
    {
        float norm = 0.0;
        bool changed = false;
        for (uint i = 0u; i < count; ++i)
        {
            const float diagonal = ccdSupportMass[i];
            const float residual = ccdSupportSpeed[i];
            const uint enabled = diagonal > 0.0 && (residual > 0.0 || ccdSupportLambda[i] > 0.0) ? 1u : 0u;
            if (pass > 0u && enabled != ccdSupportActive[i])
                changed = true;
            ccdSupportActive[i] = enabled;
            if (enabled != 0u)
                norm += residual * residual / diagonal;
        }
        if (norm <= 1.0e-12)
            break;
        const float beta = !changed && previousNorm > 0.0 ? norm / previousNorm : 0.0;
        float maximum = 1.0e30;
        float slope = 0.0;
        for (uint i = 0u; i < count; ++i)
        {
            float d = 0.0;
            if (ccdSupportActive[i] != 0u)
            {
                d = ccdSupportSpeed[i] / ccdSupportMass[i];
                if (beta > 0.0)
                    d += beta * ccdSupportDirection[i];
                if (d < 0.0)
                    maximum = min(maximum, -ccdSupportLambda[i] / d);
            }
            ccdSupportDirection[i] = d;
            ccdSupportDelta[i] = d * ccdSupportMass[i];
            slope += d * ccdSupportSpeed[i];
        }
        for (uint k = 0u; k < edgeCount; ++k)
        {
            uint2 edge;
            if (k < INX_CCD_LOCAL_EDGES)
                edge = ccdSupportEdges[k];
            else
            {
                const uint slot = k - INX_CCD_LOCAL_EDGES;
                const uint4 data = ccdContinuation[spill + slot / 2u];
                edge = (slot & 1u) == 0u ? data.xy : data.zw;
            }
            const uint i = edge.x >> 16u, j = edge.x & 65535u;
            const float value = asfloat(edge.y);
            ccdSupportDelta[i] += value * ccdSupportDirection[j];
            ccdSupportDelta[j] += value * ccdSupportDirection[i];
        }
        float curvature = 0.0;
        for (uint i = 0u; i < count; ++i)
            curvature += ccdSupportDelta[i] * ccdSupportDirection[i];
        if (curvature <= 1.0e-7 * norm || slope <= 0.0)
        {
            if (beta == 0.0)
                break;
            previousNorm = 0.0;
            continue;
        }
        const float step = min(maximum, slope / curvature);
        previousNorm = step < maximum ? norm : 0.0;
        for (uint i = 0u; i < count; ++i)
        {
            ccdSupportLambda[i] = max(0.0, ccdSupportLambda[i] + step * ccdSupportDirection[i]);
            ccdSupportSpeed[i] -= step * ccdSupportDelta[i];
        }
    }
    for (uint i = 0u; i < count; ++i)
    {
        const float reaction = ccdSupportLambda[i];
        if (reaction <= 0.0)
            continue;
        const uint row = supportRow(state, start + i);
        const uint4 p = ccdContinuation[row], n = ccdContinuation[row + 1u];
        SweepMotion a = ccdMotion[base + p.w], b = ccdMotion[base + n.w];
        const CcdImpulseResponse response = ccdImpulseResponse(world, uint2(p.w, n.w),
            asfloat(p.xyz) - a.center.xyz, asfloat(p.xyz) - b.center.xyz, asfloat(n.xyz), a, b);
        applyCcdImpulse(response, reaction, a, b);
        ccdMotion[base + p.w] = a;
        ccdMotion[base + n.w] = b;
        if (Report && i + 1u < count)
        {
            const uint previous = world * (ccdTable[0].x + 1u) + 1u + start + i;
            ccdReports[previous].impulse.xyz -= reaction * asfloat(n.xyz);
        }
    }
    return ccdSupportLambda[count - 1u];
}

float ccdRebound(uint4 settings, uint state, float speed, float restitution)
{
    // In the last recovery round a trapped elastic body can otherwise spend
    // every following interval rebounding in the same gap. Keep the normal
    // impulse and friction but let this final contact settle inelastically.
    const bool settle = (settings.w & INX_CCD_CONSERVATIVE) != 0u &&
                        ccdContinuation[state].x == settings.x;
    return !settle && speed < -asfloat(settings.z) ? -speed * restitution : 0.0;
}

void applyFreeCcdImpact<let Report : bool>(uint world, uint state, ShapeCastHit hit)
{
    const ModelDimensions size = ccdDimensions();
    const uint base = world * size.state.z;
    const uint4 geomA = ccdGeoms[hit.identity.x].indices, geomB = ccdGeoms[hit.identity.y].indices;
    const uint a = geomA.x, b = geomB.x;
    SweepMotion first = ccdMotion[base + a], second = ccdMotion[base + b];
    advanceCcdSupports(state, base, hit.normalDistance.w);
    float3 normal = hit.normalDistance.xyz;
    const float3 point = impactPoint(world, hit, first, second, normal);
    const float3 r1 = point - first.center.xyz, r2 = point - second.center.xyz;
    const float3 incoming = pointVelocity(second, r2) - pointVelocity(first, r1);
    const float speed = -dot(incoming, normal);
    const uint4 settings = ccdTable[0];
    const CollisionPairRule rule = ccdCollisionRule(
        world, hit.identity.x, hit.identity.y, geomA, geomB, (settings.w & INX_CCD_FILTER_CONNECTED) != 0u);
    const ContactMaterial material = resolveMaterial(world, uint4(hit.identity.xy, asuint(rule.pair), NoIndex),
                                                     size.layout.x, ccdTable[4].w);
    const float rebound = ccdRebound(settings, state, speed, material.extra.z);
    const uint2 pair = uint2(a, b);
    const CcdImpulseResponse n = ccdImpulseResponse(world, pair, r1, r2, normal, first, second);
    const float kn = dot(n.relative, normal);
    float impulse = kn > 0.0 ? max(0.0, (rebound - speed) / kn) : 0.0;
    const float3 relative = n.relative * impulse - incoming;
    const float3 tangent = relative - normal * dot(relative, normal);
    const float slip = length(tangent);
    float3 friction = float3(0.0);
    if (impulse > 0.0 && slip > 1.0e-5 && material.friction.x > 0.0)
    {
        const float3 axis = -tangent / slip;
        const CcdImpulseResponse t = ccdImpulseResponse(world, pair, r1, r2, axis, first, second);
        // Off-centre friction also changes normal velocity. Eliminate that
        // component before clamping to |jt| <= mu * (jn - coupling * jt).
        const float coupling = dot(t.relative, normal) / kn;
        const float kt = dot(t.relative - coupling * n.relative, axis);
        const float cone = 1.0 + material.friction.x * coupling;
        const float limit = cone > 0.0 ? material.friction.x * impulse / cone : 1.0e30;
        const float drag = kt > 0.0 ? min(slip / kt, limit) : 0.0;
        impulse -= coupling * drag;
        applyCcdImpulse(t, drag, first, second);
        friction = axis * drag;
    }
    applyCcdImpulse(n, impulse, first, second);
    if (impulse > 0.0 && ccdContinuation[state + 1u].y == 1u)
    {
        const uint prev = supportRow(state, ccdContinuation[state].y - 1u);
        ccdContinuation[state + CcdPointFrictionRow].xyz = ccdContinuation[prev].xyz;
        impulse += coupleCcdSupport<Report>(world, state, base, pair, n, kn, first, second);
    }
    ccdMotion[base + a] = first;
    ccdMotion[base + b] = second;
    impulse += solveCcdSupports<Report>(world, state, base, pair, point, normal);
    const float3 delivered = normal * impulse + friction;
    // Free bodies do not need the articulated solver's axis target row.
    ccdContinuation[state + CcdAxisTargetRow].xy = pair;
    ccdContinuation[state + CcdPointFrictionRow].xyz = asuint(point);
    ccdContinuation[state + CcdNormalImpulseRow] = asuint(float4(normal, impulse));
    ccdContinuation[state + CcdIncomingPhaseRow].xyz = asuint(incoming);
    ccdContinuation[state + CcdDeliveredLimitRow].xyz = asuint(delivered);
}

// The whole finite sequence is recorded before submission. A response arms
// the next round only when at least one world has another interval to search.
[shader("compute")]
[numthreads(1, 1, 1)]
void init_scene_ccd_rounds()
{
    const uint capacity = ccdTable[0].x;
    const uint worlds = ccdTable[4].z;
    const uint roundRows = capacity / 2u + 1u;
    for (uint row = 0u; row < roundRows + 2u; ++row)
    {
        const uint index = 4u * row;
        ccdRoundGrid[index].store(0u);
        ccdRoundGrid[index + 1u].store(worlds);
        ccdRoundGrid[index + 2u].store(1u);
        ccdRoundGrid[index + 3u].store(0u);
        if (row < roundRows)
        {
            ccdOddRoundGrid[index].store(0u);
            ccdOddRoundGrid[index + 1u].store(worlds);
            ccdOddRoundGrid[index + 2u].store(1u);
            ccdOddRoundGrid[index + 3u].store(0u);
        }
    }
}

float ccdGeometryMaxPointSpeed(uint world, uint geometry, SweepMotion motion)
{
    if (all(motion.linear.xyz == 0.0) && all(motion.angular.xyz == 0.0))
        return 0.0;
    const GeomModel shape = ccdGeoms[geometry];
    const BodyModel body = worldBody(ccdBodies, world, shape.indices.x);
    const float3 localPivot = angularLocalPivot(body, motion);
    const LocalBound bounds = ccdLocalBounds[geometry];
    const float3 center = shape.position.xyz + rotateVector(bounds.center.xyz, shape.rotation);
    const float radius = length(center - localPivot) + length(bounds.halfExtent.xyz);
    return length(motion.linear.xyz) + length(motion.angular.xyz) * radius;
}

void includeCcdTargetSpeed(inout CcdTargetSpeeds targets, float speed, uint body)
{
    if (speed > targets.speed.x)
    {
        if (body != targets.body.x)
        {
            targets.speed.y = targets.speed.x;
            targets.body.y = targets.body.x;
        }
        targets.speed.x = speed;
        targets.body.x = body;
    }
    else if (body != targets.body.x && speed > targets.speed.y)
    {
        targets.speed.y = speed;
        targets.body.y = body;
    }
}

uint ccdActiveSearchGroups()
{
    return (ccdTable[0].w & INX_CCD_HAS_ANGULAR) != 0u ? CcdAngularGroups : CcdLinearGroups;
}

void initializeSceneCcd<let Report : bool>(uint lane, uint world)
{
    const uint first = ccdStateOffset(world);
    // Lane zero publishes both control rows below. Clear only the remaining
    // header rows across the full header span.
    for (uint row = lane; row < INX_CCD_HEADER_ROWS; row += CcdScreenWidth)
        if (row >= 2u)
            ccdContinuation[first + row] = uint4(0u);
    if (lane == 0u)
        ccdWorldHasActiveSource.store(0u);
    GroupMemoryBarrierWithGroupSync();

    const ModelDimensions size = ccdDimensions();
    const uint base = world * size.state.z;
    const SweepMotion header = ccdMotion[base];
    const float dt = header.linear.w;
    const uint sourceCount = ccdSweepAt(0);
    const uint sourceOffset = 1u + 2u * size.state.z;
    const uint targetHeader = sourceOffset + sourceCount;
    const uint packedTargetCount = ccdSweepAt(targetHeader);
    const bool scanAllTargets = packedTargetCount == NoIndex;
    const uint targetCount = scanAllTargets ? size.layout.x : packedTargetCount;
    CcdTargetSpeeds local = {0.0, float2(0.0), uint2(NoIndex)};
    if (header.center.w == 0.0 && dt > 0.0)
    {
        for (uint targetIndex = lane; targetIndex < targetCount; targetIndex += CcdScreenWidth)
        {
            const uint geom = scanAllTargets ? targetIndex : ccdSweepAt(targetHeader + 1u + targetIndex);
            if (scanAllTargets && (ccdRules[geom].z & 2u) != 0u)
                continue;
            const uint b = ccdGeoms[geom].indices.x;
            if (b == 0u)
                continue;
            const SweepMotion motion = ccdMotion[base + b];
            if (all(motion.linear.xyz == 0.0) && all(motion.angular.xyz == 0.0))
                continue;
            const uint4 target = ccdBodyRow(b);
            const float spd = ccdGeometryMaxPointSpeed(world, geom, motion);
            if (target.y == NoIndex || target.z >= 2u)
                local.staticOrContinuousDynamic = max(local.staticOrContinuousDynamic, spd);
            if (scanAllTargets)
                includeCcdTargetSpeed(local, spd, b);
        }
    }
    ccdTargetSpeedScan[lane] = local;
    GroupMemoryBarrierWithGroupSync();
    // A source excludes its own body when selecting the fastest target. Keep
    // both distinct bodies at every level, including each lane's geometry scan.
    [ForceUnroll]
    for (uint stride = CcdScreenWidth / 2u; stride != 0u; stride /= 2u)
    {
        if (lane < stride)
        {
            const CcdTargetSpeeds other = ccdTargetSpeedScan[lane + stride];
            local.staticOrContinuousDynamic = max(local.staticOrContinuousDynamic, other.staticOrContinuousDynamic);
            includeCcdTargetSpeed(local, other.speed.x, other.body.x);
            includeCcdTargetSpeed(local, other.speed.y, other.body.y);
            ccdTargetSpeedScan[lane] = local;
        }
        GroupMemoryBarrierWithGroupSync();
    }
    if (header.center.w == 0.0 && dt > 0.0)
    {
        const CcdTargetSpeeds targets = ccdTargetSpeedScan[0];
        const float thresholdScale = asfloat(ccdTable[0].y);
        for (uint srcIdx = lane; srcIdx < sourceCount; srcIdx += CcdScreenWidth)
        {
            const uint geom = ccdSweepAt(sourceOffset + srcIdx);
            if ((ccdRules[geom].z & 2u) != 0u)
                continue;
            const uint a = ccdGeoms[geom].indices.x;
            const uint4 source = ccdBodyRow(a);
            if (source.z == 0u)
                continue;
            const float selfSpeed = ccdGeometryMaxPointSpeed(world, geom, ccdMotion[base + a]);
            const float otherSpeed = source.z >= 2u ? (a == targets.body.x ? targets.speed.y : targets.speed.x) :
                                                     targets.staticOrContinuousDynamic;
            if ((selfSpeed + otherSpeed) * dt >= thresholdScale * asfloat(source.w))
            {
                ccdWorldHasActiveSource.or(1u);
                break;
            }
        }
    }
    GroupMemoryBarrierWithGroupSync();

    if (lane == 0u)
    {
        const uint active = header.center.w == 0.0 && ccdWorldHasActiveSource.load() != 0u ? 1u : 0u;
        ccdContinuation[first] = uint4(active, 0u, 0u, 0u);
        ccdContinuation[first + 1u] =
            uint4(asuint(dt), 0u, asuint(ccdTargetSpeedScan[0].staticOrContinuousDynamic), 0u);
        if (Report)
            ccdReports[world * (ccdTable[0].x + 1u)].identity.x = 0u;
        if (active != 0u)
        {
            const uint roundRows = ccdTable[0].x / 2u + 1u;
            const uint4 refitHeader = ccdTable[ccdTable[3].x + 1u];
            ccdRoundGrid[0].or(ccdActiveSearchGroups());
            if (refitHeader.z != 0u)
                ccdRoundGrid[4u * roundRows].or(refitHeader.z);
            if (refitHeader.w != 0u)
                ccdRoundGrid[4u * (roundRows + 1u)].or(1u);
        }
    }
}

[shader("compute")]
[numthreads(CcdScreenWidth, 1, 1)]
void init_scene_ccd(uint lane : SV_GroupIndex, uint3 group : SV_GroupID)
{
    initializeSceneCcd<false>(lane, group.y);
}

[shader("compute")]
[numthreads(CcdScreenWidth, 1, 1)]
void init_scene_ccd_with_reports(uint lane : SV_GroupIndex, uint3 group : SV_GroupID)
{
    initializeSceneCcd<true>(lane, group.y);
}

uint4 activeCcdControl(uint lane, uint first)
{
    if (lane == 0u)
        ccdContinuationControl = ccdContinuation[first];
    GroupMemoryBarrierWithGroupSync();
    return workgroupUniformLoad(ccdContinuationControl);
}

void loadCcdBouncedBodies(uint lane, uint first)
{
    if (lane == 0u)
        ccdBouncedCount = ccdContinuation[first].z;
    for (uint row = lane; row < CcdMaxBouncedBodies / 4u; row += CcdLanes)
    {
        const uint4 bodies = ccdContinuation[first + 5u + row];
        for (uint axis = 0u; axis < 4u; ++axis)
            ccdBouncedBodies[4u * row + axis] = bodies[axis];
    }
    GroupMemoryBarrierWithGroupSync();
}

void computeCcdMaxBouncedSpeed(uint lane, uint world)
{
    const uint base = world * ccdDimensions().state.z;
    const uint count = min(ccdBouncedCount, CcdMaxBouncedBodies);
    float localMax = 0.0;
    for (uint i = lane; i < count; i += CcdLanes)
    {
        const uint body = ccdBouncedBodies[i];
        const SweepMotion motion = ccdMotion[base + body];
        const uint offset = 1u + 2u * body;
        const uint start = ccdSweepAt(offset), end = ccdSweepAt(offset + 1u);
        for (uint geom = start; geom < end; ++geom)
        {
            if ((ccdRules[geom].z & 2u) == 0u)
                localMax = max(localMax, ccdGeometryMaxPointSpeed(world, geom, motion));
        }
    }
    ccdBouncedSpeedScan[lane] = localMax;
    GroupMemoryBarrierWithGroupSync();
    [ForceUnroll]
    for (uint stride = CcdLanes / 2u; stride != 0u; stride /= 2u)
    {
        if (lane < stride)
            ccdBouncedSpeedScan[lane] = max(ccdBouncedSpeedScan[lane], ccdBouncedSpeedScan[lane + stride]);
        GroupMemoryBarrierWithGroupSync();
    }
    if (lane == 0u)
        ccdMaxBouncedSpeed = ccdBouncedSpeedScan[0];
    GroupMemoryBarrierWithGroupSync();
}

void writeCcdGroupHit(uint row, ShapeCastHit hit)
{
    ccdContinuation[row] = asuint(hit.normalDistance);
    ccdContinuation[row + 1u] = hit.identity;
    ccdContinuation[row + 2u] = asuint(hit.point);
}

ShapeCastHit readCcdGroupHit(uint row)
{
    return {asfloat(ccdContinuation[row]), ccdContinuation[row + 1u], asfloat(ccdContinuation[row + 2u])};
}

void searchSceneCcd<let Angular : bool>(uint lane, uint groupIdx, uint world)
{
    const uint first = ccdStateOffset(world);
    const uint4 control = activeCcdControl(lane, first);
    if (control.x == 0u)
        return;
    loadCcdBouncedBodies(lane, first);
    computeCcdMaxBouncedSpeed(lane, world);
    const float4 timing = asfloat(ccdContinuation[first + 1u]);
    const float duration = timing.x;
    const float staticOrContDynSpeed = timing.z;
    ShapeCastHit seed = {float4(0, 0, 0, duration), uint4(NoIndex), float4(0.0)};
    if (Angular)
    {
        seed = readCcdGroupHit(first + CcdLinearHitsRow);
        [ForceUnroll]
        for (uint g = 1u; g < CcdLinearGroups; ++g)
        {
            const ShapeCastHit linearCandidate = readCcdGroupHit(first + CcdLinearHitsRow + 3u * g);
            if (castPrecedes(linearCandidate, seed))
                seed = linearCandidate;
        }
    }
    const uint totalGroups = Angular ? CcdAngularGroups : CcdLinearGroups;
    ShapeCastHit localHit = seed;
    if (!(Angular && seed.point.w != 0.0 && seed.normalDistance.w == 0.0))
    {
        compactCcdActiveSources<Angular>(lane, world, staticOrContDynSpeed, ccdMaxBouncedSpeed);
        localHit = earliestLaneImpact<Angular>(world, groupIdx * CcdLanes + lane, totalGroups * CcdLanes,
                                               duration, staticOrContDynSpeed, ccdMaxBouncedSpeed, seed);
    }
    ccdHits[lane] = localHit;
    GroupMemoryBarrierWithGroupSync();
    [ForceUnroll]
    for (uint stride = CcdLanes / 2u; stride != 0u; stride /= 2u)
    {
        if (lane < stride && castPrecedes(ccdHits[lane + stride], ccdHits[lane]))
            ccdHits[lane] = ccdHits[lane + stride];
        GroupMemoryBarrierWithGroupSync();
    }
    if (lane == 0u)
    {
        const uint outRow = first + (Angular ? CcdAngularHitsRow : CcdLinearHitsRow) + 3u * groupIdx;
        writeCcdGroupHit(outRow, ccdHits[0]);
    }
}

void finalizeCcdSearchSelection(uint lane, uint first)
{
    const uint4 control = activeCcdControl(lane, first);
    if (control.x == 0u)
        return;
    const bool hasAngular = (ccdTable[0].w & INX_CCD_HAS_ANGULAR) != 0u;
    const uint groupCount = hasAngular ? CcdAngularGroups : CcdLinearGroups;
    const uint hitsBase = first + (hasAngular ? CcdAngularHitsRow : CcdLinearHitsRow);
    const float duration = asfloat(ccdContinuation[first + 1u].x);
    ShapeCastHit local = {float4(0, 0, 0, duration), uint4(NoIndex), float4(0.0)};
    for (uint g = lane; g < groupCount; g += CcdLanes)
    {
        const ShapeCastHit candidate = readCcdGroupHit(hitsBase + 3u * g);
        if (castPrecedes(candidate, local))
            local = candidate;
    }
    ccdHits[lane] = local;
    GroupMemoryBarrierWithGroupSync();
    [ForceUnroll]
    for (uint stride = CcdLanes / 2u; stride != 0u; stride /= 2u)
    {
        if (lane < stride && castPrecedes(ccdHits[lane + stride], ccdHits[lane]))
            ccdHits[lane] = ccdHits[lane + stride];
        GroupMemoryBarrierWithGroupSync();
    }
    if (lane == 0u)
    {
        const ShapeCastHit selected = ccdHits[0];
        uint4 state = control;
        state.w = selected.point.w != 0.0 ? NoIndex : (selected.identity.x != NoIndex ? 1u : 0u);
        ccdContinuation[first] = state;
        ccdContinuation[first + 2u] = asuint(selected.normalDistance);
        ccdContinuation[first + 3u] = selected.identity;
        ccdContinuation[first + 4u] = asuint(selected.point);
    }
    syncSweepMotion();
}

[shader("compute")]
[numthreads(CcdLanes, 1, 1)]
void search_scene_ccd(uint lane : SV_GroupIndex, uint3 group : SV_GroupID)
{
    if (group.x >= CcdLinearGroups)
        return;
    searchSceneCcd<false>(lane, group.x, group.y);
}

[shader("compute")]
[numthreads(CcdLanes, 1, 1)]
void search_scene_ccd_angular(uint lane : SV_GroupIndex, uint3 group : SV_GroupID)
{
    if (group.x >= CcdAngularGroups)
        return;
    searchSceneCcd<true>(lane, group.x, group.y);
}

bool hasSelectedCcdImpact(uint4 control)
{
    return control.x != 0u && control.w != 0u && control.w != NoIndex;
}

ShapeCastHit readSelectedCcdImpact(uint first)
{
    return {asfloat(ccdContinuation[first + 2u]), ccdContinuation[first + 3u],
            asfloat(ccdContinuation[first + 4u])};
}

uint2 ccdImpactBodies(uint4 hitIdentity)
{
    return uint2(ccdGeoms[hitIdentity.x].indices.x, ccdGeoms[hitIdentity.y].indices.x);
}

void arrestFreeCcdBody(uint base, uint row)
{
    if (ccdBodyRow(row).x == NoIndex)
        return;
    ccdMotion[base + row].linear.xyz = float3(0.0);
    ccdMotion[base + row].angular.xyz = float3(0.0);
}

void finishAtCcdLimit<let Reduced : bool>(uint first, uint base, uint count)
{
    const uint4 control = ccdContinuation[first];
    const uint4 hit = ccdContinuation[first + 3u];
    const uint2 pair = ccdImpactBodies(control.w == NoIndex ? hit.zwzw : hit);
    if (control.w == NoIndex && control.x <= ccdTable[0].x &&
        !isCcdReduced(ccdBodyRow(pair.x)) && !isCcdReduced(ccdBodyRow(pair.y)))
    {
        // No reliable normal is available. Stop just this pair at the
        // certified pose and search the remaining interval for other hits.
        arrestFreeCcdBody(base, pair.x);
        arrestFreeCcdBody(base, pair.y);
        ccdContinuation[first + 1u].y = 0u;
        return;
    }

    // With no search rounds left, or a coupled articulation, publish the
    // last certified sweep. Untouched discrete bodies keep their full step.
    for (uint row = 1u; row < count; ++row)
    {
        const uint4 layout = ccdBodyRow(row);
        if (layout.y == NoIndex || (layout.z == 0u && row != pair.x && row != pair.y))
            continue;
        uint owner = row;
        if (Reduced && isCcdReduced(layout))
            owner = ccdBodies[row].subtree.x;
        ccdMotion[base + owner].center.w = 1.0;
    }
    ccdMotion[base].center.w = CcdSolved;
    ccdContinuation[first].x = 0u;
}

// Called only after the current budget has already failed. If the same
// contacts keep recurring and even a full round budget at this rate cannot
// consume the interval, retry with shorter substeps instead of unrolling
// progressively larger copies of the same sweep.
bool ccdRepeatsWithoutProgress(uint first, uint4 control)
{
    const uint history = 6u; // Three consecutive cycles, including the smallest dispatch budget.
    if (control.z != 1u || control.y < history)
        return false;
    const float remaining = asfloat(ccdContinuation[first + 1u].x);
    const float flight = asfloat(ccdContinuation[first + 2u].w);
    if (flight * float(INX_CCD_MAX_ROUNDS) >= remaining)
        return false;
    for (uint i = 0u; i < history - 2u; ++i)
    {
        const uint index = control.y - 1u - i;
        const uint row = supportRow(first, index), previous = supportRow(first, index - 2u);
        const uint4 a = ccdContinuation[row], b = ccdContinuation[previous];
        const uint4 na = ccdContinuation[row + 1u], nb = ccdContinuation[previous + 1u];
        if (a.w != b.w || na.w != nb.w ||
            any(abs(asfloat(a.xyz) - asfloat(b.xyz)) > CastContactTolerance) ||
            any(abs(asfloat(na.xyz) - asfloat(nb.xyz)) > 1.0e-5))
            return false;
    }
    return true;
}

void advanceCcd<let Reduced : bool>(uint lane, uint world)
{
    const uint first = ccdStateOffset(world);
    const uint4 control = activeCcdControl(lane, first);
    if (control.x == 0u)
        return;

    const ModelDimensions size = ccdDimensions();
    const uint base = world * size.state.z;
    const bool found = hasSelectedCcdImpact(control);
    const bool exhausted = found && control.x > ccdTable[0].x;
    const bool failed = control.w == NoIndex || exhausted;
    const bool limit = failed && (ccdTable[0].w & INX_CCD_CONSERVATIVE) != 0u;
    if (!limit && (failed || (!found && control.y == 0u)))
    {
        if (lane == 0u)
        {
            if (control.w == NoIndex)
                ccdMotion[base].center.w = CcdUnresolved;
            else if (exhausted)
                ccdMotion[base].center.w = !Reduced && ccdRepeatsWithoutProgress(first, control)
                    ? CcdUnresolved : CcdExhausted;
            ccdContinuation[first].x = 0u;
        }
        return;
    }

    const float remaining = asfloat(ccdContinuation[first + 1u].x);
    const float duration = found || limit ? asfloat(ccdContinuation[first + 2u].w) : remaining;
    for (uint row = lane + 1u; row < size.state.z; row += CcdLanes)
    {
        const uint4 layout = ccdBodyRow(row);
        if (!Reduced || !isCcdReduced(layout))
            advanceCcdBody(base + row, layout, duration);
    }

    // All lanes read the remaining interval. Lane zero must not consume it
    // before the other subgroups have advanced their bodies.
    syncSweepMotion();
    if (lane == 0u)
    {
        if (Reduced)
            ccdAdvanceReducedCoordinates(size, world, duration);
        ccdContinuation[first + 1u].x = asuint(remaining - duration);
        if (limit)
            finishAtCcdLimit<Reduced>(first, base, size.state.z);
        else if (!found)
            ccdContinuation[first].x = 0u;
    }
}

[shader("compute")]
[numthreads(CcdLanes, 1, 1)]
void advance_reduced_ccd(uint lane : SV_GroupIndex, uint3 group : SV_GroupID)
{
    if (group.x != 0u)
        return;
    finalizeCcdSearchSelection(lane, ccdStateOffset(group.y));
    advanceCcd<true>(lane, group.y);
}

void resolveFreeCcd<let Report : bool>(uint world)
{
    const uint state = ccdStateOffset(world);
    const uint4 control = ccdContinuation[state];
    if (hasSelectedCcdImpact(control))
        applyFreeCcdImpact<Report>(world, state, readSelectedCcdImpact(state));
}

[shader("compute")]
[numthreads(1, 1, 1)]
void refresh_reduced_ccd(uint3 group : SV_GroupID)
{
    if (group.x != 0u)
        return;
    const uint first = ccdStateOffset(group.y);
    if (hasSelectedCcdImpact(ccdContinuation[first]))
        ccdUpdateReducedMotion(ccdDimensions(), group.y);
}

[shader("compute")]
[numthreads(1, 1, 1)]
void prepare_reduced_ccd_axis(uint3 group : SV_GroupID)
{
    if (group.x != 0u)
        return;
    const uint world = group.y;
    const uint first = ccdStateOffset(world);
    if (!hasSelectedCcdImpact(ccdContinuation[first]))
        return;

    const ShapeCastHit hit = readSelectedCcdImpact(first);
    const uint4 geomA = ccdGeoms[hit.identity.x].indices, geomB = ccdGeoms[hit.identity.y].indices;
    const ModelDimensions size = ccdDimensions();
    const uint base = world * size.state.z;
    uint4 dofs;
    if (!ccdPrepareImpactMass(size, world, uint2(geomA.x, geomB.x), dofs))
    {
        if ((ccdTable[0].w & INX_CCD_CONSERVATIVE) != 0u)
            finishAtCcdLimit<true>(first, base, size.state.z);
        else
        {
            ccdMotion[base].center.w = CcdUnresolved;
            ccdContinuation[first].x = 0u;
        }
        return;
    }
    ccdContinuation[first + CcdImpactTreeDofsRow] = dofs;
    const SweepMotion a = ccdMotion[base + geomA.x], b = ccdMotion[base + geomB.x];
    float3 normal = hit.normalDistance.xyz;
    const float3 point = impactPoint(world, hit, a, b, normal);
    const float3 incoming = pointVelocity(b, point - b.center.xyz) - pointVelocity(a, point - a.center.xyz);
    const float normalSpeed = -dot(incoming, normal);
    const uint4 settings = ccdTable[0];
    const CollisionPairRule rule = ccdCollisionRule(
        world, hit.identity.x, hit.identity.y, geomA, geomB, (settings.w & INX_CCD_FILTER_CONNECTED) != 0u);
    const ContactMaterial material = resolveMaterial(world, uint4(hit.identity.xy, asuint(rule.pair), NoIndex),
                                                     size.layout.x, ccdTable[4].w);
    const float rebound = ccdRebound(settings, first, normalSpeed, material.extra.z);

    ccdContinuation[first + CcdPointFrictionRow] = asuint(float4(point, material.friction.x));
    ccdContinuation[first + CcdNormalImpulseRow] = asuint(float4(normal, 0.0));
    ccdContinuation[first + CcdIncomingPhaseRow] = uint4(asuint(incoming), CcdNormalAxis);
    ccdContinuation[first + CcdAxisTargetRow] = asuint(float4(normal, rebound));
    ccdContinuation[first + CcdDeliveredLimitRow] = asuint(float4(0.0, 0.0, 0.0, 1.0e30));
}

[shader("compute")]
[numthreads(1, 1, 1)]
void apply_reduced_ccd_axis(uint3 group : SV_GroupID)
{
    if (group.x != 0u)
        return;
    const uint world = group.y;
    const uint first = ccdStateOffset(world);
    if (!hasSelectedCcdImpact(ccdContinuation[first]))
        return;
    const uint phase = ccdContinuation[first + CcdIncomingPhaseRow].w;
    if (phase == 0u)
        return;

    const ModelDimensions size = ccdDimensions();
    const uint base = world * size.state.z;
    const uint2 rows = ccdImpactBodies(ccdContinuation[first + 3u]);
    SweepMotion a = ccdMotion[base + rows.x], b = ccdMotion[base + rows.y];
    const float3 point = asfloat(ccdContinuation[first + CcdPointFrictionRow].xyz);
    const float4 axisTarget = asfloat(ccdContinuation[first + CcdAxisTargetRow]);
    const float3 axis = axisTarget.xyz;
    const float4 delivered = asfloat(ccdContinuation[first + CcdDeliveredLimitRow]);
    const float3 armA = point - a.center.xyz, armB = point - b.center.xyz;
    const CcdReducedPoint endpointA = ccdPoint(base, rows.x, a, point);
    const CcdReducedPoint endpointB = ccdPoint(base, rows.y, b, point);
    const SpatialMotion freeA = impulseResponse(world, rows.x, a, armA, axis);
    const SpatialMotion freeB = impulseResponse(world, rows.y, b, armB, axis);
    const float independent = dot(freeA.linear.xyz + freeB.linear.xyz + cross(freeA.angular.xyz, armA) +
                                  cross(freeB.angular.xyz, armB), axis);
    const float impulse = ccdApplyReducedAxisImpulse(size, world, ccdContinuation[first + CcdImpactTreeDofsRow],
        endpointA, endpointB, point, axis, independent, axisTarget.w, delivered.w);

    a.linear.xyz += freeA.linear.xyz * impulse;
    a.angular.xyz += freeA.angular.xyz * impulse;
    b.linear.xyz -= freeB.linear.xyz * impulse;
    b.angular.xyz -= freeB.angular.xyz * impulse;
    ccdMotion[base + rows.x] = a;
    ccdMotion[base + rows.y] = b;
    ccdContinuation[first + CcdDeliveredLimitRow].xyz = asuint(delivered.xyz + axis * impulse);
    if (phase == CcdNormalAxis)
        ccdContinuation[first + CcdNormalImpulseRow].w = asuint(impulse);
}

[shader("compute")]
[numthreads(1, 1, 1)]
void prepare_reduced_ccd_friction(uint3 group : SV_GroupID)
{
    if (group.x != 0u)
        return;
    const uint world = group.y;
    const uint first = ccdStateOffset(world);
    if (!hasSelectedCcdImpact(ccdContinuation[first]))
        return;

    ccdContinuation[first + CcdIncomingPhaseRow].w = 0u;
    const float4 pointFriction = asfloat(ccdContinuation[first + CcdPointFrictionRow]);
    const float4 normalImpulse = asfloat(ccdContinuation[first + CcdNormalImpulseRow]);
    const float limit = pointFriction.w * normalImpulse.w;
    if (!(limit > 0.0))
        return;

    const ModelDimensions size = ccdDimensions();
    const uint base = world * size.state.z;
    const uint2 rows = ccdImpactBodies(ccdContinuation[first + 3u]);
    const float3 point = pointFriction.xyz, normal = normalImpulse.xyz;
    const CcdReducedPoint a = ccdPoint(base, rows.x, ccdMotion[base + rows.x], point);
    const CcdReducedPoint b = ccdPoint(base, rows.y, ccdMotion[base + rows.y], point);
    const float3 relative = ccdReducedRelativeVelocity(a, b, point, ccdReducedLayout(size, world), ccdTable, ccdWork);
    const float3 tangent = relative - normal * dot(relative, normal);
    const float slip = length(tangent);
    if (slip > 1.0e-5)
    {
        ccdContinuation[first + CcdAxisTargetRow] = asuint(float4(-tangent / slip, 0.0));
        ccdContinuation[first + CcdDeliveredLimitRow].w = asuint(limit);
        ccdContinuation[first + CcdIncomingPhaseRow].w = CcdFrictionAxis;
    }
}

// Impulses change velocities at the current pose. Reuse the twists produced
// at that pose and propagate parent motion only through affected trees.
[shader("compute")]
[numthreads(1, 1, 1)]
void refresh_reduced_ccd_velocity(uint3 group : SV_GroupID)
{
    if (group.x != 0u)
        return;
    const uint world = group.y;
    const uint first = ccdStateOffset(world);
    if (!hasSelectedCcdImpact(ccdContinuation[first]) ||
        !(asfloat(ccdContinuation[first + CcdNormalImpulseRow].w) > 0.0))
        return;

    const uint2 rows = ccdImpactBodies(ccdContinuation[first + 3u]);
    const uint rootA = ccdImpactTree(rows.x);
    const uint rootB = ccdImpactTree(rows.y);
    const ModelDimensions size = ccdDimensions();
    const uint base = world * size.state.z;
    const CcdReducedLayout layout = ccdReducedLayout(size, world);
    for (uint row = 1u; row < size.state.z; ++row)
    {
        const BodyModel body = ccdBodies[row];
        const uint root = body.subtree.x, parent = body.hierarchy.x;
        if ((root != rootA && root != rootB) || !isCcdReduced(ccdBodyRow(row)))
            continue;

        SweepMotion motion = ccdMotion[base + row];
        const float3 rootArm = motion.center.xyz - ccdMotion[base + root].center.xyz;
        float3 linear = float3(0.0), angular = float3(0.0);
        if (parent != 0u)
        {
            const SweepMotion above = ccdMotion[base + parent];
            linear = pointVelocity(above, motion.center.xyz - above.center.xyz);
            angular = above.angular.xyz;
        }
        for (uint local = 0u; local < body.dofs.y; ++local)
        {
            const uint dof = body.dofs.x + local;
            const uint twist = layout.twists + 8u * dof;
            const float speed = ccdWork[layout.qvel + dof];
            const float3 spin = ccdReadVector(twist);
            linear += (ccdReadVector(twist + 4u) + cross(spin, rootArm)) * speed;
            angular += spin * speed;
        }
        motion.linear.xyz = linear;
        motion.angular.xyz = angular;
        ccdMotion[base + row] = motion;
    }
}

void finishSceneCcd<let Report : bool>(uint lane, uint world)
{
    const uint first = ccdStateOffset(world);
    const uint4 control = activeCcdControl(lane, first);
    if (control.x == 0u || control.w == 0u)
        return;
    loadCcdBouncedBodies(lane, first);
    if (lane == 0u)
    {
        const uint base = world * ccdDimensions().state.z;
        const uint4 hit = ccdContinuation[first + 3u];
        const bool arrested = control.w == NoIndex;
        const uint2 rows = ccdImpactBodies(arrested ? hit.zwzw : hit);
        recordBouncedBody(base, rows.x);
        recordBouncedBody(base, rows.y);
        const float4 normal = asfloat(ccdContinuation[first + CcdNormalImpulseRow]);
        if (!arrested && normal.w > 0.0)
        {
            ccdMarkReducedTree(base, rows.x);
            ccdMarkReducedTree(base, rows.y);
        }
        if (Report && !arrested)
        {
            const float3 point = asfloat(ccdContinuation[first + CcdPointFrictionRow].xyz);
            const float3 incoming = asfloat(ccdContinuation[first + CcdIncomingPhaseRow].xyz);
            const float3 delivered = asfloat(ccdContinuation[first + CcdDeliveredLimitRow].xyz);
            const uint reportBase = world * (ccdTable[0].x + 1u);
            ccdReports[reportBase + 1u + control.y] = {float4(point, 0.0), float4(-normal.xyz, 0.0),
                float4(incoming, 0.0), float4(-delivered, 0.0), uint4(hit.xy, NoIndex, hit.z),
                uint4(hit.w == NoIndex ? 0u : hit.w, 0u, 1u, ContactReportUnknownSeparation)};
            ccdReports[reportBase].identity.x = control.y + 1u;
        }
        ccdMotion[base].center.w = CcdSolved;
        // x is the one-based search round (zero means finished). An arrest
        // consumes a round but must not consume a support or report slot.
        const uint nextImpact = control.y + (arrested ? 0u : 1u);
        ccdContinuation[first] = uint4(control.x + 1u, nextImpact, ccdBouncedCount, 0u);
        ccdRoundGrid[4u * (control.x / 2u)].or(ccdActiveSearchGroups());
    }
    GroupMemoryBarrierWithGroupSync();
    for (uint row = lane; row < CcdMaxBouncedBodies / 4u; row += CcdLanes)
        ccdContinuation[first + 5u + row] = uint4(ccdBouncedBodies[4u * row], ccdBouncedBodies[4u * row + 1u],
                                                 ccdBouncedBodies[4u * row + 2u], ccdBouncedBodies[4u * row + 3u]);
}

[shader("compute")]
[numthreads(CcdLanes, 1, 1)]
void finish_scene_ccd(uint lane : SV_GroupIndex, uint3 group : SV_GroupID)
{
    if (group.x != 0u)
        return;
    finishSceneCcd<false>(lane, group.y);
}

[shader("compute")]
[numthreads(CcdLanes, 1, 1)]
void finish_scene_ccd_with_reports(uint lane : SV_GroupIndex, uint3 group : SV_GroupID)
{
    if (group.x != 0u)
        return;
    finishSceneCcd<true>(lane, group.y);
}

void respondFreeSceneCcd<let Report : bool>(uint lane, uint world)
{
    // All free-body state for this world belongs to this workgroup. The
    // impulse needs the poses advanced by every lane before it can run.
    finalizeCcdSearchSelection(lane, ccdStateOffset(world));
    advanceCcd<false>(lane, world);
    syncSweepMotion();
    if (lane == 0u)
        resolveFreeCcd<Report>(world);
    syncSweepMotion();
    finishSceneCcd<Report>(lane, world);
}

[shader("compute")]
[numthreads(CcdLanes, 1, 1)]
void respond_free_scene_ccd(uint lane : SV_GroupIndex, uint3 group : SV_GroupID)
{
    if (group.x != 0u)
        return;
    respondFreeSceneCcd<false>(lane, group.y);
}

[shader("compute")]
[numthreads(CcdLanes, 1, 1)]
void respond_free_scene_ccd_with_reports(uint lane : SV_GroupIndex, uint3 group : SV_GroupID)
{
    if (group.x != 0u)
        return;
    respondFreeSceneCcd<true>(lane, group.y);
}

void publishCcdVelocity(uint index, float velocity, float dt)
{
    // The discrete advance already recorded its velocity change for this substep.
    ccdPreviousAcceleration[index] += (velocity - ccdVelocities[index]) / dt;
    ccdVelocities[index] = velocity;
}

[shader("compute")]
[numthreads(64, 1, 1)]
void publish_scene_ccd(uint3 id : SV_DispatchThreadID)
{
    const ModelDimensions size = ccdDimensions();
    if (id.x >= size.state.z)
        return;
    const float phase = ccdMotion[id.y * size.state.z].center.w;
    if (id.x == 0 && phase == CcdExhausted)
        ccdContactStatus[id.y] = SceneCcdImpactCapacityExceeded;
    if (id.x == 0 && phase == CcdUnresolved)
        ccdContactStatus[id.y] = SceneCcdUnresolvedSweep;
    if (phase != CcdSolved)
        return;
    const uint4 row = ccdBodyRow(id.x);
    if (row.x == NoIndex)
        return;
    const uint index = id.y * size.state.z + id.x;
    const SweepMotion motion = ccdMotion[index];
    if (motion.center.w == 0.0)
        return;
    const BodyModel body = worldBody(ccdBodies, id.y, id.x);
    const float3 offset = rotateVector(body.inertialPosition.xyz, motion.rotation);
    const float3 position = motion.center.xyz - offset;
    const uint p = id.y * size.state.x + row.x;
    for (uint axis = 0; axis < 3; ++axis)
        ccdPositions[p + axis] = position[axis];
    for (uint lane = 0; lane < 4; ++lane)
        ccdPositions[p + 3u + lane] = motion.rotation[lane];
    const float3 velocity = motion.linear.xyz - cross(motion.angular.xyz, offset);
    const float3 spin = rotateVector(motion.angular.xyz, inverseRotation(motion.rotation));
    const uint v = id.y * size.state.y + row.y;
    const float dt = ccdMotion[id.y * size.state.z].linear.w;
    for (uint axis = 0; axis < 3; ++axis)
    {
        publishCcdVelocity(v + axis, velocity[axis], dt);
        publishCcdVelocity(v + 3 + axis, spin[axis], dt);
    }
    ccdActivity[index].group = NoIndex;
    ccdActivity[index].marker = 0u;
}

[shader("compute")]
[numthreads(64, 1, 1)]
void publish_reduced_scene_ccd(uint3 id : SV_DispatchThreadID)
{
    const ModelDimensions size = ccdDimensions();
    const uint base = id.y * size.state.z;
    if (id.x >= size.state.w || ccdMotion[base].center.w != CcdSolved)
        return;
    const JointModel joint = ccdJoint(id.x);
    const uint row = joint.indices.w;
    if (!isCcdReduced(ccdBodyRow(row)) || ccdMotion[base + ccdBodies[row].subtree.x].center.w == 0.0)
        return;
    const uint type = joint.indices.x;
    const uint nq = type == JointFree ? 7u : (type == JointBall ? 4u : 1u);
    const uint nv = type == JointFree ? 6u : (type == JointBall ? 3u : 1u);
    const uint pos = joint.indices.y, vel = joint.indices.z;
    const uint workspace = ccdWorkBase(size, id.y);
    for (uint axis = 0; axis < nq; ++axis)
        ccdPositions[id.y * size.state.x + pos + axis] = ccdWork[workspace + pos + axis];
    const float dt = ccdMotion[base].linear.w;
    for (uint axis = 0; axis < nv; ++axis)
        publishCcdVelocity(id.y * size.state.y + vel + axis, ccdWork[workspace + size.state.x + vel + axis], dt);
    if (id.x == ccdBodies[row].hierarchy.y)
    {
        ccdActivity[base + row].group = NoIndex;
        ccdActivity[base + row].marker = 0u;
    }
}
