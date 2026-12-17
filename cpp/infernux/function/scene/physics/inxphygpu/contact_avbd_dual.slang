// SPDX-FileCopyrightText: 2026 Infernux contributors
// SPDX-License-Identifier: Apache-2.0

#include "collision_geometry.slang"
#include "contact.slang"
#include "constraint_data.slang"
#include "constraint_rigid_columns.slang"
#include "contact_avbd_data.slang"
#include "prescribed_motion.slang"

[[vk::binding(0, 0)]] StructuredBuffer<uint4> settings;
// A rejected/unselected world has NoIndex here. Zero is a completed, empty contact set.
[[vk::binding(1, 0)]] StructuredBuffer<uint> worldRows;
[[vk::binding(2, 0)]] StructuredBuffer<ConstraintRow> rows;
[[vk::binding(3, 0)]] StructuredBuffer<ConstraintColumn> columns;
[[vk::binding(4, 0)]] StructuredBuffer<float> qvel;
[[vk::binding(5, 0)]] StructuredBuffer<Contact> contacts;
[[vk::binding(6, 0)]] RWStructuredBuffer<AvbdRowState> avbdRows;
[[vk::binding(7, 0)]] RWStructuredBuffer<uint> history;
[[vk::binding(8, 0)]] StructuredBuffer<CartesianFrame> frames;
[[vk::binding(9, 0)]] StructuredBuffer<float2> motion;
[[vk::binding(10, 0)]] RWStructuredBuffer<ConstraintSolveState> reactions;
[[vk::binding(12, 0)]] StructuredBuffer<float> acceptedAcceleration;
[[vk::binding(13, 0)]] StructuredBuffer<float> massFactors;
[[vk::binding(14,0)]] RWStructuredBuffer<uint> committedHistory;
[[vk::binding(15,0)]] RWStructuredBuffer<uint> gatedHistoryRows;
[[vk::binding(16,0)]] StructuredBuffer<uint> finalStatus;
[[vk::binding(17,0)]] StructuredBuffer<float> warmSmoothAcceleration;
[[vk::binding(18,0)]] StructuredBuffer<float> warmPreviousAcceleration;
[[vk::binding(19,0)]] StructuredBuffer<uint4> dualDenseBlocks;
[[vk::binding(20,0)]] StructuredBuffer<float4> dualDenseJacobians;
[[vk::binding(21,0)]] StructuredBuffer<uint4> dualLeaders;
[[vk::binding(22,0)]] StructuredBuffer<uint> dualLeaderCounts;
[[vk::binding(23,0)]] StructuredBuffer<float> acceptedDisplacement;
[[vk::binding(24,0)]] RWStructuredBuffer<AvbdRowState> positionRows;
[[vk::binding(25,0)]] StructuredBuffer<uint4> frictionTopology;
[[vk::binding(26,0)]] StructuredBuffer<DofModel> frictionDofs;
[[vk::binding(27,0)]] StructuredBuffer<SpatialMotion> frictionCenteredDofs;
[[vk::binding(28,0)]] StructuredBuffer<PrescribedMotion> frictionPrescribedMotion;
[[vk::binding(29,0)]] StructuredBuffer<uint> frictionFixedSteps;
[[vk::binding(30,0)]] RWStructuredBuffer<ConstraintRow> frictionRows;
[[vk::binding(31,0)]] RWStructuredBuffer<ConstraintColumn> frictionColumns;
[[vk::binding(60,0)]] StructuredBuffer<uint> historyWorldSelection;

// Penalties and multipliers are independent state variables (Giles et al., SIGGRAPH 2025, Eq. 11, 12, 19).
static const float AvbdLinearRamp = 1.0e4;
static const float AvbdAngularRamp = 100.0;
static const uint HistoryRecordWords = 32u;
static const uint HistoryAnchorWords = 6u;
static const uint HistoryFlags = 4u;
static const uint HistoryAnchors = 5u;
static const uint HistoryNormal = 11u;
static const uint HistoryNormalForce = 14u;
static const uint HistoryTangentForce = 15u;
static const uint HistoryTorque = 18u;
static const uint HistoryPenalty = 21u;
static const uint HistoryWitnesses = 26u;
static const float ProvisionalFriction = -1.0;
static const float NoWitnessMatch = 3.402823466e+38;
static const float MinimumSeamNormalDot = 0.9999;

float avbdRowPenaltyCap(ConstraintRow row)
{
    const float limit = row.kind == ContactRow ? abs(row.frictionLoss) : row.frictionLoss;
    return limit > 0.0 ? clamp(limit, AvbdPenaltyMin, AvbdPenaltyMax) : AvbdPenaltyMax;
}

float avbdEscalatePenalty(float penalty, float violation, float kCap, bool angular, float slopOverride = -1.0)
{
    const float slop = slopOverride >= 0.0 ? slopOverride : (angular ? 1.0e-4 : 2.0e-4);
    const float excess = max(0.0, violation - slop);
    if (excess <= 0.0)
        return penalty;
    const float baseRamp = angular ? AvbdAngularRamp : AvbdLinearRamp;
    const float scaledRamp = max(baseRamp, (angular ? 4.0 : 12.0) * penalty);
    return min(max(kCap, penalty), penalty + scaledRamp * excess);
}

bool hasRow(uint3 id)
{
    const uint count = worldRows[id.y];
    return count != NoIndex && id.x < count;
}

bool isContactLane(ConstraintRow row)
{
    return row.kind == ContactRow || row.kind == ContactFrictionRow;
}

uint2 jointHistoryCounts()
{
    if ((settings[1].w & AvbdSceneConstraints) == 0u)
        return uint2(0u);
    return settings[settings[1].z + 3u].yz;
}

uint contactHistoryWords()
{
    return 1u + settings[0].z + (HistoryRecordWords + HistoryAnchorWords) * settings[0].y;
}

uint historyGeometryOffset()
{
    const uint slots = jointHistoryCounts().y;
    return contactHistoryWords() + (slots == 0u ? 0u : 1u + 3u*slots);
}

uint historyBase(uint world)
{
    return world * (historyGeometryOffset() + 2u * settings[0].x);
}

uint contactRecord(uint base, uint source)
{
    return base + 1u + settings[0].z + source * HistoryRecordWords;
}

uint anchorScratch(uint base, uint source)
{
    return base + 1u + settings[0].z + settings[0].y * HistoryRecordWords + source * HistoryAnchorWords;
}

float3 readVector(RWStructuredBuffer<uint> storage, uint p)
{
    return asfloat(uint3(storage[p], storage[p+1u], storage[p+2u]));
}

void writeVector(RWStructuredBuffer<uint> storage, uint p, float3 value)
{
    storage[p] = asuint(value.x);
    storage[p+1u] = asuint(value.y);
    storage[p+2u] = asuint(value.z);
}

uint3 manifoldKey(Contact contact)
{
    return uint3(contact.geometry.xy, contact.identity.w);
}

uint3 storedManifold(RWStructuredBuffer<uint> sourceHistory, uint p)
{
    return uint3(sourceHistory[p], sourceHistory[p+1u], sourceHistory[p+3u]);
}

bool manifoldLess(uint3 a, uint3 b)
{
    if (a.x != b.x) return a.x < b.x;
    if (a.y != b.y) return a.y < b.y;
    return a.z < b.z;
}

struct MaterialPoint
{
    float3 a;
    float3 b;
    float3 normal;
};

MaterialPoint contactPoint(Contact contact, CartesianFrame a, CartesianFrame b)
{
    const float3 point = contact.positionDistance.xyz;
    const float3 halfGap = 0.5 * contact.positionDistance.w * contact.normalMargin.xyz;
    MaterialPoint result;
    result.a = inverseRotatePoint(a, point-halfGap-a.position.xyz);
    result.b = inverseRotatePoint(b, point+halfGap-b.position.xyz);
    result.normal = inverseRotatePoint(a, contact.normalMargin.xyz);
    return result;
}

float witnessMatchDistance(MaterialPoint current, MaterialPoint previous)
{
    const float tolerance2 = max(1.e-10, 0.0025*min(dot(current.a,current.a), dot(current.b,current.b)));
    const float3 da = previous.a-current.a, db = previous.b-current.b;
    const float da2 = dot(da,da), db2 = dot(db,db);
    return da2 <= tolerance2 && db2 <= tolerance2 && dot(current.normal,previous.normal) >= 0.99
        ? da2+db2 : NoWitnessMatch;
}

uint findHistory<let SameLeaf : bool>(RWStructuredBuffer<uint> sourceHistory, uint base, uint3 key, uint subshapeA,
                                       MaterialPoint current, out MaterialPoint previous, out float bestDistance)
{
    previous = current;
    bestDistance = NoWitnessMatch;
    const uint3 lower = SameLeaf ? key : uint3(key.xy, 0u);
    const uint count = sourceHistory[base];
    const uint range = base + historyGeometryOffset() + 2u * key.x;
    const uint begin = sourceHistory[range];
    const uint end = sourceHistory[range + 1u];
    uint lo = 0u, hi = count;
    if (begin < end && end <= count)
    {
        // The cache is rebuilt on publication. Clip the search only where the
        // accepted row map proves the hint valid after a restore or deletion.
        if (begin > 0u)
        {
            const uint before = sourceHistory[base + begin];
            if (before != NoIndex && sourceHistory[contactRecord(base, before)] < key.x)
                lo = begin;
        }
        if (end < count)
        {
            const uint after = sourceHistory[base + 1u + end];
            if (after == NoIndex || sourceHistory[contactRecord(base, after)] > key.x)
                hi = end;
        }
    }
    while (lo < hi)
    {
        const uint mid = lo + (hi-lo)/2u;
        const uint src = sourceHistory[base+1u+mid];
        if (src != NoIndex && manifoldLess(storedManifold(sourceHistory,contactRecord(base,src)), lower)) lo = mid+1u;
        else hi = mid;
    }
    // Contact rows are sorted by the two geometries and the second subshape.
    // Test the first subshape explicitly. A clipping ordinal can change corners.
    uint match = NoIndex;
    for (uint i = lo; i < count;)
    {
        const uint src = sourceHistory[base+1u+i];
        if (src == NoIndex) break;
        const uint p = contactRecord(base,src);
        const uint3 stored = storedManifold(sourceHistory, p);
        if (SameLeaf ? any(stored != key) : any(stored.xy != key.xy)) break;
        const bool matchingLeaf = SameLeaf ? stored.z == key.z : stored.z != key.z && stored.z != NoIndex;
        if (sourceHistory[p+2u] == subshapeA && matchingLeaf)
        {
            const MaterialPoint candidate = {readVector(sourceHistory,p+HistoryWitnesses),
                                             readVector(sourceHistory,p+HistoryWitnesses+3u),
                                             readVector(sourceHistory,p+HistoryNormal)};
            const float distance = SameLeaf || dot(current.normal, candidate.normal) >= MinimumSeamNormalDot
                ? witnessMatchDistance(current, candidate) : NoWitnessMatch;
            if (distance < bestDistance)
            {
                match = p;
                previous = candidate;
                bestDistance = distance;
            }
            else if (distance == bestDistance)
                match = NoIndex;
        }
        i += sourceHistory[p+HistoryFlags] & 255u;
    }
    return match;
}

float avbdConstraint(uint world, uint index)
{
    const ConstraintRow row = rows[index];
    float c = avbdRows[index].reference;
    const bool rigid = (settings[1].w & RigidContactColumns) != 0u;
    const ConstraintColumnSpan span = constraintColumnSpan(columns, settings, rigid, world, row);
    for (uint j = 0u; j < row.layout.y; ++j)
    {
        const ConstraintColumn col = readConstraintColumn(columns, span, rigid, j);
        c += col.value * motion[world * settings[1].y + col.dof].x;
    }
    return c;
}

void avbdLoadDualBlockDx<let Position : bool>(uint motionBase, uint block, out float dx[6])
{
    if (block == NoIndex)
    {
        [ForceUnroll]
        for (uint k = 0u; k < 6u; ++k) dx[k] = 0.0;
        return;
    }
    const uint firstDof = motionBase + 6u * block;
    [ForceUnroll]
    for (uint k = 0u; k < 6u; ++k)
        dx[k] = Position ? acceptedDisplacement[firstDof + k] : motion[firstDof + k].x;
}

float avbdDenseConstraintLoaded(uint index, uint4 blocks, float dxA[6], float dxB[6], float reference)
{
    float c = reference;
    if (blocks.x == NoIndex && blocks.y == NoIndex)
        return c;
    const uint jacBase = 3u * index;
    const float4 p1 = dualDenseJacobians[jacBase + 1u];
    if (blocks.x != NoIndex)
    {
        const float4 p0 = dualDenseJacobians[jacBase];
        c += p0.x*dxA[0] + p0.y*dxA[1] + p0.z*dxA[2] + p0.w*dxA[3] + p1.x*dxA[4] + p1.y*dxA[5];
    }
    if (blocks.y != NoIndex)
    {
        const float4 p2 = dualDenseJacobians[jacBase + 2u];
        c += p1.z*dxB[0] + p1.w*dxB[1] + p2.x*dxB[2] + p2.y*dxB[3] + p2.z*dxB[4] + p2.w*dxB[5];
    }
    return c;
}

float avbdDenseConstraint<let Position : bool>(uint world, uint index, float reference)
{
    const uint motionBase = world * settings[1].y;
    const uint4 blocks = dualDenseBlocks[index];
    float dxA[6], dxB[6];
    avbdLoadDualBlockDx<Position>(motionBase, blocks.x, dxA);
    avbdLoadDualBlockDx<Position>(motionBase, blocks.y, dxB);
    return avbdDenseConstraintLoaded(index, blocks, dxA, dxB, reference);
}

// The independent-body mass factor is upper triangular, M = U^T U.
// Each block occupies 36 words in ascending generalized-coordinate order.
float avbdDirectionalMobility(uint base, float jacobian[6])
{
    float y[6];
    float w = 0.0;
    for (uint i=0u; i<6u; ++i)
    {
        float v = jacobian[i];
        for (uint j=0u; j<i; ++j) v -= massFactors[base+6u*j+i]*y[j];
        y[i] = v/massFactors[base+7u*i];
        w += y[i]*y[i];
    }
    return w;
}

float avbdRowDynamicSpeed(uint world, ConstraintRow row)
{
    const bool rigid = (settings[1].w & RigidContactColumns) != 0u;
    const ConstraintColumnSpan span = constraintColumnSpan(columns, settings, rigid, world, row);
    const uint dofBase = world*settings[1].y;
    float speed = 0.0;
    for (uint i=0u; i<row.layout.y; ++i)
    {
        const ConstraintColumn col = readConstraintColumn(columns, span, rigid, i);
        speed += col.value * qvel[dofBase+col.dof];
    }
    return speed;
}

float avbdDirectionalPenalty(uint world, ConstraintRow row, float h, out float dynamicSpeed)
{
    uint a = NoIndex, b = NoIndex;
    float ja[6] = {0,0,0,0,0,0}, jb[6] = {0,0,0,0,0,0};
    const bool rigid = (settings[1].w & RigidContactColumns) != 0u;
    const ConstraintColumnSpan span = constraintColumnSpan(columns, settings, rigid, world, row);
    const uint dofBase = world*settings[1].y;
    dynamicSpeed = 0.0;
    for (uint i=0u; i<row.layout.y; ++i)
    {
        const ConstraintColumn c = readConstraintColumn(columns, span, rigid, i);
        dynamicSpeed += c.value * qvel[dofBase+c.dof];
        const uint block = c.dof/6u;
        if (a == NoIndex) a = block;
        if (block == a) ja[c.dof%6u] += c.value;
        else { b = block; jb[c.dof%6u] += c.value; }
    }
    const uint base = dofBase*6u;
    float w = 0.0;
    if (a != NoIndex) w = avbdDirectionalMobility(base+36u*a,ja);
    if (b != NoIndex) w += avbdDirectionalMobility(base+36u*b,jb);
    return w > 0.0 ? clamp(1.0/(w*h*h),AvbdPenaltyMin,AvbdPenaltyMax) : AvbdPenaltyMin;
}

void avbdSetupRows<let Reduced : bool, let Stabilized : bool>(uint3 id)
{
    id.x += id.z * (65535u * 64u);
    if (!hasRow(id)) return;
    const uint idx = id.y * settings[0].z + id.x;
    const ConstraintRow row = rows[idx];
    AvbdRowState state = {0.0, 0.0, 0.0, 0.0};
    const float h = asfloat(settings[2u + id.y].x);
    const bool contactLane = isContactLane(row);
    const bool hard = (row.contactDim & AvbdHardRole) != 0u;
    float dynamicSpeed, initialPenalty = 0.0;
    if (!Reduced && (contactLane || hard))
    {
        initialPenalty = avbdDirectionalPenalty(id.y, row, h, dynamicSpeed);
    }
    else
    {
        dynamicSpeed = avbdRowDynamicSpeed(id.y, row);
        if (Reduced && (contactLane || hard))
            initialPenalty = massFactors[id.y*(settings[1].y+settings[0].z)+settings[1].y+id.x];
    }
    if (contactLane)
    {
        // The emitted velocity includes prescribed motion. Dynamic motion is
        // already represented by J*dx, and must not also enter the reference.
        const float prescribed = row.state.z - dynamicSpeed;
        state.reference = h * prescribed;
        state.penalty = initialPenalty;
        if (Stabilized && row.kind == ContactFrictionRow && row.layout.w >= 1u && row.layout.w <= 2u &&
            id.x >= row.layout.w)
        {
            const ConstraintRow normalRow = rows[idx - row.layout.w];
            const float normalCap = avbdRowPenaltyCap(normalRow);
            const float basePenalty = normalRow.frictionLoss < 0.0 ?
                min(initialPenalty, normalRow.diagonal / (h * h)) : initialPenalty;
            state.penalty = min(normalCap, 2.5 * basePenalty);
        }
        if (row.kind == ContactRow)
        {
            if (Stabilized)
            {
                // A six-column contact with positive frictionLoss has one free body against a
                // prescribed support. Sleeping dynamic peers negate frictionLoss so resting
                // pair compliance stays continuous across sleep transitions.
                const float cap = avbdRowPenaltyCap(row);
                const bool prescribedSupport = row.layout.y <= 6u && row.frictionLoss > 0.0;
                const float pairPenalty = min(cap, row.diagonal / (h * h));
                state.penalty = prescribedSupport ? max(state.penalty, cap) :
                                (row.frictionLoss < 0.0 ? max(AvbdPenaltyMin, pairPenalty) :
                                 max(state.penalty, pairPenalty));
            }
            const Contact contact = contacts[id.y*settings[0].y+row.layout.z];
            // Narrow phase saw the prescribed shape's endpoint, not its old pose.
            const float initialGap = row.state.x - row.state.y - h*prescribed;
            const bool impact = row.state.z < -contact.extra.w && contact.extra.z > 0.0 &&
                                (initialGap <= 0.0 || initialGap + h*row.state.z < 0.0);
            // Stabilized scene contacts remove old penetration in the post-stabilization
            // pass, positionally, so the velocity solve only prevents new penetration.
            const float slop = asfloat(settings[2u + id.y].z);
            const float relaxed = Stabilized ? 0.0 : (1.0-AvbdAlpha)*min(initialGap + slop, 0.0);
            state.reference += relaxed + (impact ? h*contact.extra.z*row.state.z : max(initialGap, 0.0));
        }
    }
    else
    {
        // A finite spring, damper, motor or armature keeps its emitted law.
        // D*(aref-J*a) = -(D/h²)*(J*dx - h*J*v - h²*aref).
        state.reference = -h*(dynamicSpeed + h*row.state.w);
        state.penalty = row.diagonal/(h*h);
        state.cap = isFrictionConstraint(row.kind) ? row.frictionLoss : 0.0;
        if (hard)
        {
            // The emitter includes prescribed motion and the point/axis Jdot*v
            // term in the geometric reference. Relax only the old position error.
            if ((row.contactDim & AvbdAxisLockRole) == 0u)
            {
                const float gap = row.state.x-row.state.y;
                const float initialGap = gap-h*(row.state.z-dynamicSpeed);
                const float relaxed = row.kind == EqualityRow ? (1.0-AvbdAlpha)*initialGap :
                    max(initialGap,0.0)+(1.0-AvbdAlpha)*min(initialGap,0.0);
                state.reference += relaxed-gap;
            }
            state.penalty = max(state.penalty, initialPenalty);
            if (Stabilized && row.kind == EqualityRow && (row.contactDim & AvbdAxisLockRole) == 0u)
            {
                // Fixed joint anchors have a mass-scaled stiffness budget. Seed
                // it immediately so the first load is supported within this step.
                state.penalty = max(state.penalty, avbdRowPenaltyCap(row));
            }
        }
    }
    avbdRows[idx] = state;
}

[shader("compute")]
[numthreads(64,1,1)]
void avbd_setup_rows(uint3 id : SV_DispatchThreadID)
{
    avbdSetupRows<false, false>(id);
}

[shader("compute")]
[numthreads(64,1,1)]
void avbd_setup_stabilized_rows(uint3 id : SV_DispatchThreadID)
{
    avbdSetupRows<false, true>(id);
}

// Solve for a correction around the accepted velocity displacement. Contact
// normals and hard joints correct the remaining geometric error. Reactions
// from the velocity phase stay in avbdRows.
[shader("compute")]
[numthreads(64,1,1)]
void avbd_stabilize_rows(uint3 id : SV_DispatchThreadID)
{
    id.x += id.z * (65535u * 64u);
    if (!hasRow(id)) return;
    const uint idx = id.y * settings[0].z + id.x;
    const ConstraintRow row = rows[idx];
    AvbdRowState state = avbdRows[idx];
    float reference = 0.0;
    if (row.kind == ContactRow)
    {
        const float gap = row.state.x - row.state.y + asfloat(settings[2u + id.y].z);
        reference = avbdDenseConstraint<true>(id.y, idx, gap);
        if (dualDenseBlocks[idx].y == NoIndex && row.frictionLoss > 0.0)
            state.penalty = max(state.penalty, avbdRowPenaltyCap(row));
    }
    else if ((row.contactDim & AvbdHardRole) != 0u && (row.contactDim & AvbdAxisLockRole) == 0u)
    {
        const float h = asfloat(settings[2u + id.y].x);
        // Recover the geometric error and frame curvature from the emitted
        // reference. The accepted displacement already includes the velocity.
        const float gap = -h * (h * row.state.w + row.state.z);
        reference = avbdDenseConstraint<true>(id.y, idx, gap);
        state.penalty = max(state.penalty, avbdRowPenaltyCap(row));
    }
    else if (row.kind == LimitRow)
        reference = max(0.0, avbdDenseConstraint<true>(id.y, idx, state.reference));
    state.reference = reference;
    state.multiplier = 0.0;
    positionRows[idx] = state;
}

[shader("compute")]
[numthreads(64,1,1)]
void avbd_setup_reduced_rows(uint3 id : SV_DispatchThreadID)
{
    avbdSetupRows<true, false>(id);
}

bool isNearestCurrentWitness<let SameLeaf : bool>(uint3 id, uint dim, Contact contact, CartesianFrame a,
                                                   CartesianFrame b, MaterialPoint previous, float distance,
                                                   uint previousLeaf)
{
    // The previous witness must also prefer this point. A split can retain one
    // reaction, and coincident points share no reaction until they separate.
    for (uint side=0u; side<2u; ++side)
    {
        uint i = side == 0u ? id.x-1u : id.x+dim;
        while (i < worldRows[id.y])
        {
            const ConstraintRow row = rows[id.y*settings[0].z+i];
            if (!isContactLane(row)) break;
            const Contact other = contacts[id.y*settings[0].y+row.layout.z];
            if (SameLeaf ? any(manifoldKey(other) != manifoldKey(contact)) : any(other.geometry.xy != contact.geometry.xy))
                break;
            if (other.identity.z == contact.identity.z)
            {
                const MaterialPoint point = contactPoint(other, a, b);
                const float candidateDistance = witnessMatchDistance(point, previous);
                // Across a seam, give an eligible current witness on the historical leaf first claim.
                if (SameLeaf ? candidateDistance <= distance
                             : candidateDistance != NoWitnessMatch &&
                               (other.identity.w == previousLeaf ||
                                (dot(point.normal, previous.normal) >= MinimumSeamNormalDot && candidateDistance <= distance)))
                    return false;
            }
            if (side == 0u) i -= row.layout.w+1u;
            else i += row.contactDim;
        }
    }
    return true;
}

void warmContacts<let QuasiStaticScale : bool, let IndependentBodies : bool>(
    uint3 id, RWStructuredBuffer<uint> sourceHistory)
{
    id.x += id.z * (65535u * 64u);
    if (!hasRow(id)) return;
    const uint idx = id.y*settings[0].z + id.x;
    const ConstraintRow normal = rows[idx];
    if ((normal.contactDim & AvbdHardRole) != 0u)
    {
        if ((normal.contactDim & AvbdArticulationRole) != 0u)
            return;
        const uint h = historyBase(id.y)+contactHistoryWords();
        const uint p = h+1u+3u*avbdJointSlot(normal,jointHistoryCounts().x);
        if (sourceHistory[h] != 0u && sourceHistory[h] == sourceHistory[p])
        {
            AvbdRowState s = avbdRows[idx];
            s.multiplier = AvbdAlpha*AvbdGamma*asfloat(sourceHistory[p+1u]);
            s.penalty = min(avbdRowPenaltyCap(normal), max(s.penalty,AvbdGamma*asfloat(sourceHistory[p+2u])));
            avbdRows[idx] = s;
        }
        return;
    }
    if (normal.kind != ContactRow || normal.layout.w != 0u) return;
    const Contact contact = contacts[id.y*settings[0].y+normal.layout.z];
    if (normal.contactDim >= 3u)
    {
        // One circular tangent penalty, invariant under rotations in the contact plane.
        AvbdRowState tx=avbdRows[idx+1u], ty=avbdRows[idx+2u];
        const float k=2.0/(1.0/tx.penalty+1.0/ty.penalty);
        tx.penalty=k; ty.penalty=k;
        avbdRows[idx+1u]=tx; avbdRows[idx+2u]=ty;
    }
    // Narrow phase samples the prescribed endpoint. Only dynamic travel remains, including
    // gravity, external forces and angular motion at this witness. The y lane is the free
    // inertial target even when a previous support reaction changes the initial iterate.
    float freeTravel = 0.0;
    const bool rigid = (settings[1].w & RigidContactColumns) != 0u;
    const ConstraintColumnSpan span = constraintColumnSpan(columns, settings, rigid, id.y, normal);
    const uint motionBase = id.y*settings[1].y;
    for (uint j = 0u; j < normal.layout.y; ++j)
    {
        const ConstraintColumn col = readConstraintColumn(columns, span, rigid, j);
        freeTravel += col.value * motion[motionBase+col.dof].y;
    }
    const float touching = (contact.geometry.w & ContactProximity) != 0u ? 0.0 : contact.bitangent.w;
    const bool separates = normal.state.x - normal.state.y + freeTravel > touching;
    if (separates && normal.contactDim < 3u)
        return;

    const uint base = historyBase(id.y);
    const uint ng = settings[0].x;
    const CartesianFrame a = frames[id.y*ng + contact.geometry.x];
    const CartesianFrame b = frames[id.y*ng + contact.geometry.y];
    const float3 n = contact.normalMargin.xyz, t = contact.tangentAdhesion.xyz, u = contact.bitangent.xyz;
    const MaterialPoint current = contactPoint(contact,a,b);
    const uint dst = anchorScratch(base, normal.layout.z);
    if (normal.contactDim >= 3u)
    {
        writeVector(history, dst, current.a);
        writeVector(history, dst+3u, current.b);
    }
    MaterialPoint previous = current;
    float distance = NoWitnessMatch;
    uint p = separates ? NoIndex :
        findHistory<true>(sourceHistory, base, manifoldKey(contact), contact.identity.z, current, previous, distance);
    bool nearest = false;
    if (p != NoIndex)
        nearest = isNearestCurrentWitness<true>(id, normal.contactDim, contact, a, b, previous, distance, contact.identity.w);
    else if (IndependentBodies && !separates && contact.identity.z == NoIndex && contact.identity.w != NoIndex &&
             normal.layout.y != 0u)
    {
        // Mesh triangles can change while a rigid body keeps the same support. Limit the
        // cross-leaf search to one moving block and the same material pair.
        const uint first = readConstraintColumn(columns, span, rigid, 0u).dof / 6u;
        const uint last = readConstraintColumn(columns, span, rigid, normal.layout.y - 1u).dof / 6u;
        if (first == last)
        {
            p = findHistory<false>(sourceHistory, base, manifoldKey(contact), contact.identity.z, current, previous, distance);
            if (p != NoIndex)
                nearest = isNearestCurrentWitness<false>(id, normal.contactDim, contact, a, b, previous, distance,
                                                         sourceHistory[p+3u]);
        }
    }
    const bool wokeSleepingPeer = nearest && IndependentBodies && normal.layout.y == 12u &&
                                  (sourceHistory[p + HistoryFlags] & 512u) != 0u;
    if (!nearest || wokeSleepingPeer)
    {
        const float h = asfloat(settings[2u + id.y].x);
        const float kCap = avbdRowPenaltyCap(normal);
        AvbdRowState ns0 = avbdRows[idx];
        const bool dynamicPair = normal.layout.y == 12u || normal.frictionLoss < 0.0;
        if (IndependentBodies && QuasiStaticScale && dynamicPair && normal.layout.y != 0u &&
            (normal.state.x - normal.state.y) <= 1.0e-4 && normal.diagonal > 0.0)
        {
            const uint blockA = readConstraintColumn(columns, span, rigid, 0u).dof / 6u;
            const uint blockB = readConstraintColumn(columns, span, rigid, normal.layout.y - 1u).dof / 6u;
            const float invH = 1.0 / h;
            const float h2 = h * h;
            const uint dA = motionBase + 6u * blockA;
            const float3 vA = (float3(motion[dA].y, motion[dA + 1u].y, motion[dA + 2u].y) -
                               h2 * float3(warmSmoothAcceleration[dA], warmSmoothAcceleration[dA + 1u], warmSmoothAcceleration[dA + 2u])) * invH;
            float maxWorldSpeedSq = dot(vA, vA);
            if (blockB != blockA)
            {
                const uint dB = motionBase + 6u * blockB;
                const float3 vB = (float3(motion[dB].y, motion[dB + 1u].y, motion[dB + 2u].y) -
                                   h2 * float3(warmSmoothAcceleration[dB], warmSmoothAcceleration[dB + 1u], warmSmoothAcceleration[dB + 2u])) * invH;
                maxWorldSpeedSq = max(maxWorldSpeedSq, dot(vB, vB));
            }
            if (maxWorldSpeedSq <= 6.4e-3)
            {
                // Newly woken or cold resting dynamic contacts (including awake-on-sleeping)
                // lack historical multipliers; stiffen by pair reduced mass while world speed is low.
                const float stiffNormal = min(kCap, 16.0 * normal.diagonal / h2);
                ns0.penalty = max(ns0.penalty, stiffNormal);
                avbdRows[idx] = ns0;
                if (normal.contactDim >= 3u && normal.frictionLoss < 0.0)
                {
                    const float tangentK = min(kCap, 1.5 * stiffNormal);
                    avbdRows[idx+1u].penalty = max(avbdRows[idx+1u].penalty, tangentK);
                    avbdRows[idx+2u].penalty = max(avbdRows[idx+2u].penalty, tangentK);
                }
            }
        }
        if (normal.contactDim >= 3u)
        {
            const float seedPenalty = normal.diagonal > 0.0 ? min(ns0.penalty, normal.diagonal / (h * h)) : ns0.penalty;
            const float seedFn = max(0.0, -seedPenalty * (ns0.reference + freeTravel));
            if (seedFn > 0.0)
            {
                // A cold contact can seed friction before it has a normal multiplier.
                avbdRows[idx].cap = ProvisionalFriction;
                const float seedCap = contact.friction.x * seedFn;
                avbdRows[idx+1u].cap = seedCap;
                avbdRows[idx+2u].cap = seedCap;
                for (uint j=3u; j<normal.contactDim; ++j)
                    avbdRows[idx+j].cap = rows[idx+j].frictionLoss * seedFn;
            }
        }
        return;
    }
    const uint flags = sourceHistory[p+HistoryFlags], oldDim = flags & 255u;
    float scale = IndependentBodies ? 1.0 : (AvbdAlpha * AvbdGamma);
    if (QuasiStaticScale)
    {
        float smoothA = 0.0, smoothB = 0.0, prevA = 0.0, prevB = 0.0;
        uint firstBlock = NoIndex;
        for (uint j = 0u; j < normal.layout.y; ++j)
        {
            const ConstraintColumn col = readConstraintColumn(columns, span, rigid, j);
            const float sTerm = col.value * warmSmoothAcceleration[motionBase+col.dof];
            const float pTerm = col.value * warmPreviousAcceleration[motionBase+col.dof];
            if (IndependentBodies)
            {
                if (col.dof % 6u < 3u)
                {
                    const uint block = col.dof / 6u;
                    if (firstBlock == NoIndex) firstBlock = block;
                    if (block == firstBlock) { smoothA += sTerm; prevA += pTerm; }
                    else { smoothB += sTerm; prevB += pTerm; }
                }
            }
            else
            {
                smoothA += sTerm;
                prevA += pTerm;
            }
        }
        // Discount the whole contact reaction after an impact. Scaling only
        // the normal component can move a previously sticking pair to the cone boundary.
        // When a dynamic peer is sleeping (layout.y == 6 && frictionLoss < 0), its smooth
        // gravity term is equal and opposite to the awake endpoint's linear gravity projection.
        const bool sleepingDynamicPeer = IndependentBodies && normal.layout.y == 6u && normal.frictionLoss < 0.0;
        const float sustained = sleepingDynamicPeer ? abs(smoothA) : (max(0.0, -smoothA) + max(0.0, -smoothB));
        const float shock = max(0.0, prevA) + max(0.0, prevB);
        const float closing = IndependentBodies ? max(0.0, -normal.state.z) / asfloat(settings[2u + id.y].x) : 0.0;
        // A new approach velocity and the previous impulse both make the
        // historical reaction less representative of steady support.
        const float load = sustained + 0.5;
        const float ratio = shock / load;
        const float closureRatio = closing / load;
        // Discount the impact contribution more strongly for rigid blocks, where
        // a stale reaction can rebound through a stack after the impact has passed.
        const float shockRatioSquared = (IndependentBodies ? 1.5 : 1.0) * ratio * ratio;
        scale /= 1.0 + shockRatioSquared + closureRatio * closureRatio;
    }
    const float fn = scale * asfloat(sourceHistory[p+HistoryNormalForce]);
    const float kCap = avbdRowPenaltyCap(normal);
    AvbdRowState ns = avbdRows[idx];
    ns.multiplier = fn;
    ns.penalty = min(kCap, max(ns.penalty, AvbdGamma*asfloat(sourceHistory[p+HistoryPenalty])));
    avbdRows[idx] = ns;
    if (normal.contactDim < 3u) return;
    const float cap = contact.friction.x * fn;
    float2 ft = float2(0.0);
    if (oldDim >= 3u)
    {
        const float3 oldTangent = rotatePoint(a, readVector(sourceHistory, p+HistoryTangentForce));
        ft = avbdDiskForce(scale*float2(dot(t, oldTangent), dot(u, oldTangent)), cap);
    }
    float3 oldTorque = float3(0.0);
    if (normal.contactDim > 3u && oldDim > 3u)
        oldTorque = rotatePoint(a, readVector(sourceHistory, p+HistoryTorque));
    if (oldDim >= 3u && (flags & 256u) != 0u && cap > 0.0)
    {
        const MaterialPoint anchor = {readVector(sourceHistory,p+HistoryAnchors),
                                      readVector(sourceHistory,p+HistoryAnchors+3u), previous.normal};
        // Keep numerical reactions across coherent witnesses even when the old
        // sticking anchor has left the matching neighborhood.
        if (witnessMatchDistance(current, anchor) < NoWitnessMatch)
        {
            writeVector(history, dst, anchor.a);
            writeVector(history, dst+3u, anchor.b);
            // Before the first dual update a positive bound identifies retained
            // anchors. The dual then replaces it with the solved sticking margin.
            avbdRows[idx].cap = cap;
        }
    }
    for (uint j=1u; j<normal.contactDim; ++j)
    {
        AvbdRowState ts = avbdRows[idx+j];
        if (j <= 2u)
        {
            ts.cap = cap;
            if (oldDim >= 3u)
            {
                ts.multiplier = ft[j-1u];
                ts.penalty = min(kCap, max(ts.penalty,AvbdGamma*asfloat(sourceHistory[p+HistoryPenalty+1u])));
            }
        }
        else
        {
            ts.cap = rows[idx+j].frictionLoss * fn;
            const float3 axis = j==3u ? n : (j==4u ? t : u);
            if (j < oldDim)
            {
                ts.multiplier = clamp(scale*dot(axis,oldTorque), -ts.cap, ts.cap);
                ts.penalty = min(kCap, max(ts.penalty,AvbdGamma*asfloat(sourceHistory[p+HistoryPenalty+j-1u])));
            }
        }
        avbdRows[idx+j]=ts;
    }
}

float3 prescribedAnchorDrift(uint geometry, uint world, uint stride, uint step, float3 offset)
{
    const uint row = frictionTopology[geometry].y;
    if (row == NoIndex)
        return float3(0.0);
    const PrescribedMotion prescribed = frictionPrescribedMotion[world * stride + row];
    return prescribed.step == step ? cross(prescribed.angular.xyz, offset) : float3(0.0);
}

void rebaseFriction<let Prescribed : bool>(uint3 id)
{
    id.x += id.z * (65535u * 64u);
    if (!hasRow(id))
        return;
    const uint4 limits = settings[0], config = settings[1];
    const uint idx = id.y * limits.z + id.x;
    // Only read immutable tags while other lanes are updating tangent states.
    if (frictionRows[idx].kind != ContactRow || frictionRows[idx].layout.w != 0u ||
        frictionRows[idx].contactDim < 3u || avbdRows[idx].cap <= 0.0)
        return;

    const ConstraintRow normal = frictionRows[idx];
    const Contact contact = contacts[id.y * limits.y + normal.layout.z];
    const uint frameBase = id.y * limits.x;
    const CartesianFrame a = frames[frameBase + contact.geometry.x];
    const CartesianFrame b = frames[frameBase + contact.geometry.y];
    const uint scratch = anchorScratch(historyBase(id.y), normal.layout.z);
    const float3 point = contact.positionDistance.xyz;
    const float3 offsetA = (a.position.xyz - point) + rotatePoint(a, readVector(history, scratch));
    const float3 offsetB = (b.position.xyz - point) + rotatePoint(b, readVector(history, scratch + 3u));
    const float3 t = contact.tangentAdhesion.xyz, u = contact.bitangent.xyz;
    const float3 anchorError = offsetB - offsetA;
    float3 prescribedDrift = float3(0.0);
    if (Prescribed)
    {
        uint records, bytes;
        frictionPrescribedMotion.GetDimensions(records, bytes);
        const uint stride = records / config.z;
        const uint step = frictionFixedSteps[id.y] + 1u;
        prescribedDrift = prescribedAnchorDrift(contact.geometry.y, id.y, stride, step, offsetB) -
                          prescribedAnchorDrift(contact.geometry.x, id.y, stride, step, offsetA);
    }
    const float2 prescribedSpeed = float2(dot(t, prescribedDrift), dot(u, prescribedDrift));
    const uint tangentColumn = frictionRows[idx + 1u].layout.x;
    const uint bitangentColumn = frictionRows[idx + 2u].layout.x;
    // Revisit the same ordered DOF chains emitted for the normal, including
    // shared ancestors whose two signed contributions occupy distinct columns.
    uint dofA = contactBodyTopology(frictionTopology, id.y, contact.geometry.x, limits.x, config.x).x;
    uint dofB = contactBodyTopology(frictionTopology, id.y, contact.geometry.y, limits.x, config.x).x;
    const uint dofBase = id.y * config.y;
    const bool rigid = (config.w & RigidContactColumns) != 0u;
    const uint hardCapacity = rigid ? rigidHardColumnCapacity(settings) : 0u;
    const uint columnBase = rigid ? rigidContactColumnBase(limits, id.y, hardCapacity) :
                                    id.y * limits.w;
    if (normal.layout.y == 6u && dofA != NoIndex && dofB != NoIndex)
    {
        const uint activeDof = rigid
            ? frictionColumns[rigidContactHeader(limits, id.y, hardCapacity, normal.layout.z)].dof * 6u + 5u
            : frictionColumns[columnBase + tangentColumn].dof;
        if (dofA != activeDof)
            dofA = NoIndex;
        if (dofB != activeDof)
            dofB = NoIndex;
    }
    precise float2 speedChange = prescribedSpeed;
    for (uint j = 0u; j < normal.layout.y; ++j)
    {
        const uint dof = nextContactDof(dofA, dofB);
        const bool first = dof == dofA;
        const float3 angular = frictionCenteredDofs[dofBase + dof].angular.xyz;
        const float3 velocity = first ? -cross(angular, offsetA) : cross(angular, offsetB);
        const float2 delta = float2(dot(t, velocity), dot(u, velocity));
        if (rigid)
        {
            addRigidContactCoefficient(frictionColumns, columnBase + tangentColumn / 2u, j, delta.x);
            addRigidContactCoefficient(frictionColumns, columnBase + bitangentColumn / 2u, j, delta.y);
        }
        else
        {
            frictionColumns[columnBase + tangentColumn + j].value += delta.x;
            frictionColumns[columnBase + bitangentColumn + j].value += delta.y;
        }
        speedChange += delta * qvel[dofBase + dof];
        if (first)
            dofA = frictionDofs[dof].indices.y;
        else
            dofB = frictionDofs[dof].indices.y;
    }

    const float h = asfloat(settings[2u + id.y].x);
    const float tangentSpeed = frictionRows[idx + 1u].state.z + speedChange.x;
    const float bitangentSpeed = frictionRows[idx + 2u].state.z + speedChange.y;
    frictionRows[idx + 1u].state.z = tangentSpeed;
    frictionRows[idx + 1u].state.w = -tangentSpeed / h;
    frictionRows[idx + 2u].state.z = bitangentSpeed;
    frictionRows[idx + 2u].state.w = -bitangentSpeed / h;
    const float2 oldReference = float2(avbdRows[idx + 1u].reference, avbdRows[idx + 2u].reference);
    const float2 reference = AvbdAlpha * (oldReference + h * prescribedSpeed) +
                            (1.0 - AvbdAlpha) * float2(dot(t, anchorError), dot(u, anchorError));
    avbdRows[idx + 1u].reference = reference.x;
    avbdRows[idx + 2u].reference = reference.y;
}

[shader("compute")]
[numthreads(64,1,1)]
void avbd_rebase_friction(uint3 id : SV_DispatchThreadID)
{
    rebaseFriction<false>(id);
}

[shader("compute")]
[numthreads(64,1,1)]
void avbd_rebase_prescribed_friction(uint3 id : SV_DispatchThreadID)
{
    rebaseFriction<true>(id);
}

uint historySubstepAddress(uint world)
{
    return historyBase(settings[1].z) + world;
}

[shader("compute")]
[numthreads(1,1,1)]
void avbd_begin_history(uint3 id : SV_DispatchThreadID)
{
    if (historyWorldSelection[id.y] != 0u)
        history[historySubstepAddress(id.y)] = 0u;
}

[shader("compute")]
[numthreads(1,1,1)]
void avbd_gate_history_after_ccd(uint3 id : SV_DispatchThreadID)
{
    if (finalStatus[id.y] != 0u)
        gatedHistoryRows[id.y] = NoIndex;
}

[shader("compute")]
[numthreads(64,1,1)]
void avbd_warm_contacts(uint3 id : SV_DispatchThreadID)
{
    warmContacts<false, false>(id,history);
}

[shader("compute")]
[numthreads(64,1,1)]
void avbd_warm_substep_contacts(uint3 id : SV_DispatchThreadID)
{
    if (history[historySubstepAddress(id.y)] == 0u)
        warmContacts<false, false>(id,committedHistory);
    else
        warmContacts<false, false>(id,history);
}

[shader("compute")]
[numthreads(64,1,1)]
void avbd_warm_independent_contacts(uint3 id : SV_DispatchThreadID)
{
    warmContacts<true, true>(id,history);
}

[shader("compute")]
[numthreads(64,1,1)]
void avbd_warm_independent_substep_contacts(uint3 id : SV_DispatchThreadID)
{
    if (history[historySubstepAddress(id.y)] == 0u)
        warmContacts<true, true>(id,committedHistory);
    else
        warmContacts<true, true>(id,history);
}

[shader("compute")]
[numthreads(64,1,1)]
void avbd_warm_reduced_contacts(uint3 id : SV_DispatchThreadID)
{
    warmContacts<true, false>(id,history);
}

[shader("compute")]
[numthreads(64,1,1)]
void avbd_warm_reduced_substep_contacts(uint3 id : SV_DispatchThreadID)
{
    if (history[historySubstepAddress(id.y)] == 0u)
        warmContacts<true, false>(id,committedHistory);
    else
        warmContacts<true, false>(id,history);
}

void avbdClearSeparatedFriction(uint idx, uint contactDim)
{
    AvbdRowState x = avbdRows[idx+1u];
    AvbdRowState y = avbdRows[idx+2u];
    if (x.cap > 0.0 || y.cap > 0.0 || x.multiplier != 0.0 || y.multiplier != 0.0)
    {
        x.multiplier = 0.0; x.cap = 0.0;
        y.multiplier = 0.0; y.cap = 0.0;
        avbdRows[idx+1u] = x;
        avbdRows[idx+2u] = y;
    }
    for (uint j=3u; j<contactDim; ++j)
    {
        AvbdRowState s = avbdRows[idx+j];
        if (s.cap != 0.0 || s.multiplier != 0.0)
        {
            s.multiplier = 0.0;
            s.cap = 0.0;
            avbdRows[idx+j] = s;
        }
    }
}

void avbdUpdateHardDual(uint idx, uint kind, float c, float kCap, bool angular)
{
    AvbdRowState s = avbdRows[idx];
    s.multiplier = avbdScalarForce(s, kind, c);
    if (kind == EqualityRow || s.multiplier > 0.0)
    {
        const float violation = kind == EqualityRow ? abs(c) : max(0.0, -c);
        s.penalty = avbdEscalatePenalty(s.penalty, violation, kCap, angular);
    }
    avbdRows[idx] = s;
}

void avbdUpdateContactDual<let UseDense : bool>(uint world, uint idx, uint contactDim, float kCap, float mu)
{
    AvbdRowState ns = avbdRows[idx];
    uint4 blocksN = uint4(0u);
    float dxA[6] = {0,0,0,0,0,0}, dxB[6] = {0,0,0,0,0,0};
    float c;
    if (UseDense)
    {
        const uint motionBase = world * settings[1].y;
        blocksN = dualDenseBlocks[idx];
        avbdLoadDualBlockDx<false>(motionBase, blocksN.x, dxA);
        avbdLoadDualBlockDx<false>(motionBase, blocksN.y, dxB);
        c = avbdDenseConstraintLoaded(idx, blocksN, dxA, dxB, ns.reference);
    }
    else
    {
        c = avbdConstraint(world, idx);
    }
    const float fn = max(0.0, avbdTrial(ns,c));
    const float previousFn = ns.multiplier;
    ns.multiplier = fn;
    if (fn > 0.0 && c < 0.0)
        ns.penalty = avbdEscalatePenalty(ns.penalty, -c, kCap, false);
    if (contactDim < 3u)
    {
        if (fn > 0.0 || previousFn != 0.0)
            avbdRows[idx] = ns;
        return;
    }
    if (fn <= 0.0)
    {
        if (previousFn != 0.0 || ns.cap != 0.0)
        {
            ns.cap = 0.0;
            avbdRows[idx] = ns;
            avbdClearSeparatedFriction(idx, contactDim);
        }
        return;
    }
    AvbdRowState x = avbdRows[idx+1u], y = avbdRows[idx+2u];
    float2 ct;
    if (UseDense)
    {
        // Contact row emission uses the same ordered DOF span for every axis.
        ct.x = avbdDenseConstraintLoaded(idx+1u, blocksN, dxA, dxB, x.reference);
        ct.y = avbdDenseConstraintLoaded(idx+2u, blocksN, dxA, dxB, y.reference);
    }
    else
    {
        ct = float2(avbdConstraint(world,idx+1u), avbdConstraint(world,idx+2u));
    }
    const float2 trial = float2(avbdTrial(x,ct.x), avbdTrial(y,ct.y));
    const float cap = (UseDense ? mu : rows[idx+1u].frictionLoss) * fn;
    const float magnitude = length(trial);
    const float2 ft = magnitude > cap ? trial * (cap / magnitude) : trial;
    x.multiplier = ft.x; y.multiplier = ft.y;
    if (magnitude < cap)
        x.penalty = avbdEscalatePenalty(x.penalty, length(ct), kCap, false, 0.0);
    // An interior trial force retains the tangential material anchors for the
    // next step. A finite-iteration displacement residual is corrected there.
    ns.cap = max(0.0, cap-magnitude);
    avbdRows[idx] = ns;
    y.penalty = x.penalty;
    x.cap = cap; y.cap = cap;
    avbdRows[idx+1u]=x; avbdRows[idx+2u]=y;
    for (uint j=3u; j<contactDim; ++j)
    {
        AvbdRowState s = avbdRows[idx+j];
        s.cap = rows[idx+j].frictionLoss * fn;
        const float error = UseDense ? avbdDenseConstraintLoaded(idx+j, blocksN, dxA, dxB, s.reference)
                                     : avbdConstraint(world,idx+j);
        s.multiplier = clamp(avbdTrial(s,error), -s.cap, s.cap);
        if (abs(s.multiplier) < s.cap)
            s.penalty = avbdEscalatePenalty(s.penalty, abs(error), kCap, true);
        avbdRows[idx+j]=s;
    }
}

[shader("compute")]
[numthreads(64,1,1)]
void avbd_update_dual(uint3 id : SV_DispatchThreadID)
{
    id.x += id.z * (65535u * 64u);
    if (!hasRow(id)) return;
    const uint idx = id.y*settings[0].z+id.x;
    const ConstraintRow normal = rows[idx];
    if ((normal.contactDim & AvbdHardRole) != 0u)
        avbdUpdateHardDual(idx, normal.kind, avbdConstraint(id.y, idx), avbdRowPenaltyCap(normal),
                           (normal.contactDim & AvbdAngularRole) != 0u);
    else if (normal.kind == ContactRow && normal.layout.w == 0u)
        avbdUpdateContactDual<false>(id.y, idx, normal.contactDim, avbdRowPenaltyCap(normal), 0.0);
}

[shader("compute")]
[numthreads(64,1,1)]
void avbd_update_leader_dual(uint3 id : SV_DispatchThreadID)
{
    id.x += id.z * (65535u * 64u);
    const uint world = id.y;
    const uint leaderCount = dualLeaderCounts[world];
    if (leaderCount == NoIndex || id.x >= leaderCount)
        return;

    const uint4 leader = dualLeaders[world * settings[0].z + id.x];
    const uint idx = leader.x;
    const uint packedMeta = leader.y;
    const float kCap = asfloat(leader.z);

    if ((packedMeta & AvbdHardRole) != 0u)
        avbdUpdateHardDual(idx, (packedMeta >> 8u) & 0xffu, avbdDenseConstraint<false>(world, idx, avbdRows[idx].reference), kCap,
                           (packedMeta & AvbdAngularRole) != 0u);
    else
        avbdUpdateContactDual<true>(world, idx, packedMeta & 31u, kCap, asfloat(leader.w));
}

void publishHistory(uint3 id, RWStructuredBuffer<uint> destination)
{
    id.x += id.z * (65535u * 64u);
    if (!hasRow(id)) return;
    const uint idx = id.y*settings[0].z+id.x;
    const ConstraintRow row = rows[idx];
    const uint base = historyBase(id.y);
    destination[base+1u+id.x] = isContactLane(row) ? row.layout.z : NoIndex;
    if ((row.contactDim & AvbdHardRole) != 0u)
    {
        if ((row.contactDim & AvbdArticulationRole) != 0u)
            return;
        const uint header=base+contactHistoryWords();
        const uint p=header+1u+3u*avbdJointSlot(row,jointHistoryCounts().x);
        const AvbdRowState s=avbdRows[idx];
        destination[p]=destination[header]+1u;
        destination[p+1u]=asuint(s.multiplier);
        destination[p+2u]=asuint(s.penalty);
        return;
    }
    if (row.kind != ContactRow || row.layout.w != 0u) return;
    const Contact contact = contacts[id.y*settings[0].y+row.layout.z];
    const uint rowBase = id.y * settings[0].z;
    const uint geometry = contact.geometry.x;
    const uint range = base + historyGeometryOffset() + 2u * geometry;
    if (id.x == 0u)
        destination[range] = 0u;
    else
    {
        const ConstraintRow previous = rows[idx - 1u];
        if (!isContactLane(previous) || contacts[id.y * settings[0].y + previous.layout.z].geometry.x != geometry)
            destination[range] = id.x;
    }
    const uint tail = id.x + row.contactDim;
    if (tail >= worldRows[id.y])
        destination[range + 1u] = tail;
    else
    {
        const ConstraintRow next = rows[rowBase + tail];
        if (!isContactLane(next) || contacts[id.y * settings[0].y + next.layout.z].geometry.x != geometry)
            destination[range + 1u] = tail;
    }
    const CartesianFrame a = frames[id.y*settings[0].x+contact.geometry.x];
    const CartesianFrame b = frames[id.y*settings[0].x+contact.geometry.y];
    const MaterialPoint witness = contactPoint(contact,a,b);
    const uint p = contactRecord(base,row.layout.z), scratch = anchorScratch(base,row.layout.z);
    const AvbdRowState ns = avbdRows[idx];
    destination[p] = contact.geometry.x; destination[p+1u] = contact.geometry.y;
    destination[p+2u] = contact.identity.z; destination[p+3u] = contact.identity.w;
    writeVector(destination,p+HistoryWitnesses,witness.a);
    writeVector(destination,p+HistoryWitnesses+3u,witness.b);
    writeVector(destination,p+HistoryNormal,witness.normal);
    destination[p+HistoryNormalForce] = asuint(ns.multiplier);
    destination[p+HistoryPenalty] = asuint(ns.penalty);
    bool stick = false;
    float3 tangent = float3(0.0), torque = float3(0.0);
    if (row.contactDim >= 3u)
    {
        const AvbdRowState tx = avbdRows[idx+1u], ty = avbdRows[idx+2u];
        destination[p+HistoryPenalty+1u] = asuint(tx.penalty);
        tangent = tx.multiplier*contact.tangentAdhesion.xyz + ty.multiplier*contact.bitangent.xyz;
        stick = ns.cap > 0.0;
        for (uint j=3u; j<row.contactDim; ++j)
        {
            const AvbdRowState s = avbdRows[idx+j];
            const float3 axis = j==3u ? contact.normalMargin.xyz : (j==4u ? contact.tangentAdhesion.xyz : contact.bitangent.xyz);
            torque += s.multiplier*axis;
            destination[p+HistoryPenalty+j-1u] = asuint(s.penalty);
        }
    }
    const uint sleepingPeerBit = (row.layout.y == 6u && row.frictionLoss < 0.0) ? 512u : 0u;
    destination[p+HistoryFlags] = row.contactDim | (stick ? 256u : 0u) | sleepingPeerBit;
    if (row.contactDim >= 3u)
    {
        writeVector(destination,p+HistoryAnchors,stick ? readVector(history,scratch) : witness.a);
        writeVector(destination,p+HistoryAnchors+3u,stick ? readVector(history,scratch+3u) : witness.b);
        writeVector(destination,p+HistoryTangentForce,inverseRotatePoint(a,tangent));
        if (row.contactDim > 3u)
            writeVector(destination,p+HistoryTorque,inverseRotatePoint(a,torque));
    }
}

void publishHistoryHeader(uint3 id, RWStructuredBuffer<uint> destination)
{
    const uint count = worldRows[id.y];
    if (count == NoIndex) return;
    const uint base = historyBase(id.y);
    destination[base] = count;
    const uint slots = jointHistoryCounts().y;
    if (slots > 0u)
    {
        const uint header = base+contactHistoryWords();
        const uint epoch = destination[header]+1u;
        if (epoch == 0u)
            for (uint slot=0u; slot<slots; ++slot)
                destination[header+1u+3u*slot] = 0u;
        destination[header] = epoch;
    }
}

[shader("compute")]
[numthreads(64,1,1)]
void avbd_publish_history(uint3 id : SV_DispatchThreadID)
{
    publishHistory(id,history);
}

[shader("compute")]
[numthreads(64,1,1)]
void avbd_publish_substep_history(uint3 id : SV_DispatchThreadID)
{
    if (history[historySubstepAddress(id.y)] + 1u == settings[settings[1].z+3u].w)
        publishHistory(id,committedHistory);
    else
        publishHistory(id,history);
}

[shader("compute")]
[numthreads(1,1,1)]
void avbd_publish_history_header(uint3 id : SV_DispatchThreadID)
{
    publishHistoryHeader(id,history);
}

[shader("compute")]
[numthreads(1,1,1)]
void avbd_publish_substep_history_header(uint3 id : SV_DispatchThreadID)
{
    if (worldRows[id.y] == NoIndex) return;
    const uint address = historySubstepAddress(id.y);
    const uint next = history[address]+1u;
    if (next == settings[settings[1].z+3u].w)
        publishHistoryHeader(id,committedHistory);
    else
        publishHistoryHeader(id,history);
    history[address] = next;
}

[shader("compute")]
[numthreads(64,1,1)]
void avbd_publish_reactions(uint3 id : SV_DispatchThreadID)
{
    id.x += id.z * (65535u * 64u);
    if (!hasRow(id)) return;
    const uint idx = id.y*settings[0].z+id.x;
    const ConstraintRow row = rows[idx];
    const AvbdRowState s = avbdRows[idx];
    const bool rigid = (settings[1].w & RigidContactColumns) != 0u;
    const ConstraintColumnSpan span = constraintColumnSpan(columns, settings, rigid, id.y, row);
    float residual = -row.state.w;
    for (uint j=0u; j<row.layout.y; ++j)
    {
        const ConstraintColumn col = readConstraintColumn(columns, span, rigid, j);
        residual += col.value*acceptedAcceleration[id.y*settings[1].y+col.dof];
    }
    if ((row.contactDim & AvbdHardRole) != 0u)
    {
        const bool active = row.kind == EqualityRow || s.multiplier > 0.0;
        const float h = asfloat(settings[2u+id.y].x);
        reactions[idx] = {residual,0.0,s.multiplier,active ? QuadraticConstraint : SatisfiedConstraint,
                          0.0,active ? h*h*s.penalty : 0.0};
        return;
    }
    if (!isContactLane(row))
    {
        const ConstraintEvaluation result = evaluateScalarRow(row,residual);
        reactions[idx] = {residual,0.0,result.force,result.state,s.cap,
                          result.state == QuadraticConstraint ? row.diagonal : 0.0};
        return;
    }
    uint classification = SatisfiedConstraint;
    if (row.kind == ContactRow && s.multiplier > 0.0) classification = QuadraticConstraint;
    else if (row.kind == ContactFrictionRow && s.cap > 0.0)
    {
        if (row.layout.w <= 2u)
        {
            const uint first = idx+1u-row.layout.w;
            classification = avbdRows[first-1u].cap > 0.0 ? QuadraticConstraint : PositiveFrictionLimit;
        }
        else classification = abs(s.multiplier) < s.cap ? QuadraticConstraint :
                              (s.multiplier > 0.0 ? NegativeFrictionLimit : PositiveFrictionLimit);
    }
    const float h = asfloat(settings[2u+id.y].x);
    // Sliding curvature uses the material anchor error at the accepted velocity displacement.
    const float slip = row.kind == ContactFrictionRow && row.layout.w <= 2u && classification == PositiveFrictionLimit ?
                       avbdConstraint(id.y,idx)/(h*h) : 0.0;
    reactions[idx] = {residual,slip,s.multiplier,classification,row.kind == ContactRow ? 0.0 : s.cap,
                      classification == QuadraticConstraint ? h*h*s.penalty : 0.0};
}
