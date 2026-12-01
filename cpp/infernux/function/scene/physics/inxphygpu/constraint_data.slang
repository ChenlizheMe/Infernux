// SPDX-FileCopyrightText: 2025 The Newton Developers
// SPDX-FileCopyrightText: 2026 Infernux contributors
// SPDX-License-Identifier: Apache-2.0

static const uint EllipticCone = 1;
static const uint UnclampedReference = 2;
static const uint DisableWarmstart = 4;
static const uint DiscreteConstraints = 8;
static const uint ImplicitContactStabilization = 16;
// Contact friction rows are bounded by mu times the contact's own normal force (decoupled
// Coulomb friction) instead of sharing the soft elliptic cone with the normal row. The soft
// cone converts tangential slip into normal force, which launches sliding bodies at large
// timesteps; the decoupled bound keeps sliding contacts on the surface and sticking contacts
// exactly still.
static const uint CoulombFriction = 32;

static const uint ContactRow = 0;
static const uint EqualityRow = 1;
static const uint LimitRow = 2;
static const uint FrictionRow = 3;
static const uint TendonLimitRow = 4;
static const uint TendonFrictionRow = 5;
// Tangential or torsional row of a Coulomb contact. Its frictionLoss holds the friction
// coefficient; the force bound is that coefficient times the normal row's current force.
static const uint ContactFrictionRow = 6;

bool isFrictionConstraint(uint kind)
{
    return kind == FrictionRow || kind == TendonFrictionRow;
}

static const uint SatisfiedConstraint = 0;
static const uint QuadraticConstraint = 1;
static const uint NegativeFrictionLimit = 2;
static const uint PositiveFrictionLimit = 3;
static const uint EllipticMiddleState = 4;
static const float ContactSolverMinValue = 1.0e-15;

struct ConstraintRow
{
    uint4 layout; // first column, nonzero count, source index, ordinal within source block
    float4 state; // distance, include margin, J*qvel, reference acceleration
    float diagonal; // inverse regularization
    float frictionLoss;
    uint kind;
};

struct ConstraintColumn
{
    uint dof;
    float value;
};

struct TransposedConstraint
{
    uint row;
    float value;
};

struct ConstraintEvaluation : IDifferentiable
{
    float force;
    float cost;
    uint state;
};

struct ConstraintSolveState
{
    float residual;
    float ray;
    float force;
    uint state;
    float bound;  // Force bound of a Coulomb friction row, fixed for one line search.
    float weight; // Effective SPD curvature weight for block-Hessian preconditioning.
};

static const ConstraintEvaluation SatisfiedRow = {0.0, 0.0, SatisfiedConstraint};

[Differentiable]
ConstraintEvaluation evaluateQuadratic(float residual, float diagonal)
{
    return {-diagonal * residual, 0.5 * diagonal * residual * residual, QuadraticConstraint};
}

[Differentiable]
ConstraintEvaluation evaluateFriction(float residual, float diagonal, float friction)
{
    if (friction <= 0.0)
        return {0.0, 0.0, SatisfiedConstraint};
    const float radius = friction / diagonal;
    if (residual <= -radius)
        return {friction, friction * (-0.5 * radius - residual), NegativeFrictionLimit};
    if (residual >= radius)
        return {-friction, friction * (residual - 0.5 * radius), PositiveFrictionLimit};
    return evaluateQuadratic(residual, diagonal);
}

[Differentiable]
ConstraintEvaluation evaluateUnilateral(float residual, float diagonal)
{
    return residual >= 0.0 ? SatisfiedRow : evaluateQuadratic(residual, diagonal);
}

ConstraintEvaluation evaluateScalarRow(ConstraintRow row, float residual)
{
    if (row.kind == EqualityRow)
        return evaluateQuadratic(residual, row.diagonal);
    if (isFrictionConstraint(row.kind))
        return evaluateFriction(residual, row.diagonal, row.frictionLoss);
    return evaluateUnilateral(residual, row.diagonal);
}

struct CoulombPairEvaluation : IDifferentiable
{
    float2 force;
    float weight;
    uint state;
};

[Differentiable]
CoulombPairEvaluation evaluateCoulombPair(float2 slip, float diagonal, float bound)
{
    if (bound <= 0.0)
        return {float2(0.0), 0.0, SatisfiedConstraint};
    // At exactly zero slip the active sticking branch has slope -diagonal.
    if (dot(slip, slip) == 0.0)
        return {-diagonal * slip, diagonal, QuadraticConstraint};
    const float magnitude = length(slip);
    if (diagonal * magnitude <= bound)
        return {-diagonal * slip, diagonal, QuadraticConstraint};
    return {-bound * slip / magnitude, min(diagonal, bound / max(magnitude, ContactSolverMinValue)),
            PositiveFrictionLimit};
}

struct EllipticConeEvaluation : IDifferentiable
{
    float force;
    float cost;
    float tangent;
    uint state;
};

[Differentiable]
EllipticConeEvaluation evaluateEllipticCone(float residual, float tangentSquared, float diagonal, float mu)
{
    const float normal = residual * mu;
    if (tangentSquared == 0.0)
        return {0.0, 0.0, 0.0, normal >= 0.0 ? SatisfiedConstraint : QuadraticConstraint};
    const float tangent = sqrt(tangentSquared);
    if (normal >= mu * tangent)
        return {0.0, 0.0, tangent, SatisfiedConstraint};
    if (mu * normal + tangent <= 0.0)
        return {0.0, 0.0, tangent, QuadraticConstraint};
    const float dm = diagonal / max(ContactSolverMinValue, mu * mu * (1.0 + mu * mu));
    const float gap = normal - mu * tangent;
    return {-dm * gap * mu, 0.5 * dm * gap * gap, tangent, EllipticMiddleState};
}

[Differentiable]
float ellipticTangentForce(EllipticConeEvaluation cone, float residual, float friction)
{
    return -cone.force * residual * friction * friction / max(ContactSolverMinValue, cone.tangent);
}
