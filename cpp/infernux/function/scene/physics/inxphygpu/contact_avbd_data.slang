// SPDX-FileCopyrightText: 2026 Infernux contributors
// SPDX-License-Identifier: Apache-2.0

#pragma once

static const uint AvbdSceneConstraints = 128u;
static const uint AvbdHardRole = 0x80000000u;
static const uint AvbdAngularRole = 0x40000000u;
static const uint AvbdAxisLockRole = 0x20000000u;
static const uint AvbdArticulationRole = 0x10000000u;
static const uint AvbdJointSlots = 32u;
static const uint AvbdParallelColors = 12u;
static const uint AvbdGraphColors = AvbdParallelColors + 1u;
static const uint AvbdGraphHeaderWords = 1u + AvbdGraphColors;
static const uint AvbdHubDegreeThreshold = 16u;
static const uint AvbdLargeHubDegreeThreshold = 48u;
static const uint AvbdLanesPerBody = 8u;
static const uint AvbdTeamsPerGroup = 8u;
static const uint AvbdPrimalGroupThreads = AvbdTeamsPerGroup * AvbdLanesPerBody;
static const uint AvbdHubLanesPerBody = 16u;
static const uint AvbdHubsPerContactGroup = AvbdPrimalGroupThreads / AvbdHubLanesPerBody;
static const uint AvbdContactLanesPerBody = 4u;
static const uint AvbdBodiesPerContactGroup = AvbdPrimalGroupThreads / AvbdContactLanesPerBody;
static const float AvbdAlpha = 0.99;
static const float AvbdGamma = 0.999;
static const float AvbdPenaltyMin = 1.0;
static const float AvbdPenaltyMax = 1.0e10;

uint avbdOverflowScheduleBase(uint blocks, uint rows, uint worlds, uint world)
{
    return worlds * (AvbdGraphHeaderWords + blocks + 2u * rows) + world * blocks;
}

void syncAvbdGroupStorage()
{
    __target_switch
    {
    case wgsl: __intrinsic_asm "storageBarrier(); workgroupBarrier()";
    default:
        AllMemoryBarrierWithGroupSync();
    }
}

uint avbdHardRole(uint slot, bool angular)
{
    return AvbdHardRole | (angular ? AvbdAngularRole : 0u) | slot;
}

uint avbdLimitRole(uint coordinate, bool locked, bool upper)
{
    // Structural rows have slots 0..5. Each coordinate keeps separate slots
    // for a bilateral lock, a lower stop and an upper stop across row compaction.
    return avbdHardRole(6u + 3u*coordinate + (locked ? 0u : (upper ? 2u : 1u)), coordinate >= 3u);
}

uint avbdJointSlot(ConstraintRow row, uint jointCount)
{
    const uint slot = row.contactDim & 31u;
    return (row.contactDim & AvbdAxisLockRole) != 0u ? AvbdJointSlots*jointCount+6u*row.layout.z+slot :
                                                     AvbdJointSlots*row.layout.z+slot;
}

bool avbdValidJointHistoryRole(ConstraintRow row, uint2 counts, uint bodyCount)
{
    if ((row.contactDim & AvbdHardRole) == 0u)
        return true;
    if ((row.contactDim & AvbdArticulationRole) != 0u)
        return row.kind == LimitRow && (row.contactDim & 0x2fffffffu) == 0u;
    if ((row.kind != EqualityRow && row.kind != LimitRow) || (row.contactDim & 0x1fffffe0u) != 0u)
        return false;
    const bool lock = (row.contactDim & AvbdAxisLockRole) != 0u;
    const uint slot = row.contactDim & 31u;
    const bool angular = (row.contactDim & AvbdAngularRole) != 0u;
    if (lock && (row.layout.z >= bodyCount || slot >= 6u || angular != (slot >= 3u) || row.kind != EqualityRow))
        return false;
    if (!lock && (row.layout.z >= counts.x || slot >= 27u ||
        (slot < 6u ? row.kind != EqualityRow :
         (angular != (slot >= 15u) || (row.kind == EqualityRow) != ((slot-6u)%3u == 0u)))))
        return false;
    return avbdJointSlot(row,counts.x) < counts.y;
}

float avbdPairPenaltyCap(float inverseWeightA, float inverseWeightB, float h)
{
    const float wPair = inverseWeightA + inverseWeightB;
    if (wPair <= 0.0)
        return AvbdPenaltyMax;
    const float minPositiveW = (inverseWeightA > 0.0 && inverseWeightB > 0.0)
                                   ? min(inverseWeightA, inverseWeightB)
                                   : max(inverseWeightA, inverseWeightB);
    const float kPair = 1.0 / max(wPair * h * h, ContactSolverMinValue);
    const float kHeavy = 1.0 / max(minPositiveW * h * h, ContactSolverMinValue);
    return clamp(min(1024.0 * kHeavy, 4096.0 * kPair), AvbdPenaltyMin, 1.0e9);
}

ConstraintRow avbdSceneHardRow(ConstraintRow row, uint flags, uint role, float inverseWeight, float bias, float h)
{
    if ((flags & AvbdSceneConstraints) != 0u && (role & AvbdHardRole) != 0u)
    {
        // Preserve the signed geometric error and velocity for consumers. The
        // full geometric reference separates Jdot*v from material spring gains.
        row.contactDim = role;
        const float kPair = inverseWeight > 0.0 ? 1.0 / max(inverseWeight * h * h, ContactSolverMinValue) : AvbdPenaltyMax;
        row.frictionLoss = clamp(64.0 * kPair, AvbdPenaltyMin, 1.0e9);
        row.state.w = -((row.state.x-row.state.y)/h+row.state.z)/h - 0.5 * bias;
    }
    return row;
}

struct AvbdRowState
{
    float reference;  // Initial constraint in metres or radians. C = reference + J * displacement.
    float penalty;    // Force per metre, or torque per radian.
    float multiplier; // Signed force or torque in the direction of the emitted Jacobian.
    float cap;        // Tangential force radius. Normal rows retain the sticking force margin for history.
};

float avbdTrial(AvbdRowState state, float constraint)
{
    return state.multiplier - state.penalty * constraint;
}

float avbdCoulombRadius(AvbdRowState normal, float constraint, float coefficient)
{
    return coefficient * max(0.0, avbdTrial(normal, constraint));
}

float avbdVelocityFrictionCap(AvbdRowState normal, float constraint, AvbdRowState tangent0, float coefficient)
{
    const float fnTrial = avbdTrial(normal, constraint);
    if (fnTrial <= 0.0)
        return 0.0;
    if (tangent0.cap > 0.0 || normal.multiplier > 0.0 || normal.cap != 0.0)
        return tangent0.cap;
    return coefficient * fnTrial;
}

bool avbdUnilateralRow(uint kind)
{
    return kind == ContactRow || kind == LimitRow;
}

// Accumulate the missed energy of a previously inactive unilateral row at
// the full Newton step, and the first fraction at which any such row activates.
void avbdIncludeHinge(float oldTrial, float newTrial, float penalty,
                      inout float twiceBound, inout float onset)
{
    if (newTrial > 0.0)
    {
        twiceBound += newTrial * (newTrial / penalty);
        onset = min(onset, -oldTrial / (newTrial - oldTrial));
    }
}

float avbdHingeFraction(float descent, float twiceBound, float onset)
{
    if (twiceBound <= 0.0)
        return 1.0;
    // After onset the missed quadratic is bounded by the full-step error
    // scaled by ((fraction - onset) / (1 - onset))^2. Minimize this bound
    // together with the local Newton model.
    const float tail = 1.0 - onset;
    const float scaled = descent * tail * tail;
    return onset + tail * (scaled / (scaled + twiceBound));
}

// Active-set unilateral curvature (zero when separated) and Moreau-Yosida
// majorizer curvature for bounded scalar friction/motor rows.
float avbdScalarCurvature(AvbdRowState state, uint kind, float constraint)
{
    if (kind == EqualityRow)
        return state.penalty;
    const float trial = avbdTrial(state, constraint);
    if (kind == ContactFrictionRow || isFrictionConstraint(kind))
    {
        if (state.cap <= 0.0)
            return 0.0;
        const float mag = abs(trial);
        return mag > state.cap ? state.penalty * (state.cap / mag) : state.penalty;
    }
    return (trial > 0.0 || constraint < 0.0) ? state.penalty : 0.0;
}

// The caller includes constraint_data.slang before this file.
float avbdScalarForce(AvbdRowState state, uint kind, float constraint)
{
    const float force = avbdTrial(state, constraint);
    if (kind == EqualityRow)
        return force;
    if (kind == ContactFrictionRow || isFrictionConstraint(kind))
        return clamp(force, -state.cap, state.cap);
    return max(0.0, force);
}

float2 avbdDiskForce(float2 trial, float cap)
{
    const float magnitude = length(trial);
    return magnitude > cap ? trial * (cap / magnitude) : trial;
}
