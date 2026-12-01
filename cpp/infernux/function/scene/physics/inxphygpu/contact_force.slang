// SPDX-FileCopyrightText: 2026 Infernux contributors
// SPDX-License-Identifier: Apache-2.0

#include "constraint_data.slang"

static const uint ContactAxes = 6;

struct ContactSignal : IDifferentiable
{
    float values[ContactAxes];
};

[Differentiable]
ContactSignal contactForce<let Coulomb : bool>(ContactSignal residual, ContactSignal diagonal,
                                                ContactSignal coefficient)
{
    ContactSignal result = {};
    if (Coulomb)
    {
        result.values[0] = evaluateUnilateral(residual.values[0], diagonal.values[0]).force;
        if (diagonal.values[1] > 0.0)
        {
            const bool pair = diagonal.values[2] > 0.0;
            const float2 slip = float2(residual.values[1], pair ? residual.values[2] : 0.0);
            const float2 force = evaluateCoulombPair(slip, diagonal.values[1], coefficient.values[1]).force;
            result.values[1] = force.x;
            result.values[2] = pair ? force.y : 0.0;
        }
        [ForceUnroll]
        for (uint axis = 3; axis < ContactAxes; ++axis)
        {
            if (diagonal.values[axis] > 0.0)
                result.values[axis] = evaluateFriction(residual.values[axis], diagonal.values[axis],
                                                       coefficient.values[axis]).force;
        }
    }
    else if (diagonal.values[1] <= 0.0)
        result.values[0] = evaluateUnilateral(residual.values[0], diagonal.values[0]).force;
    else
    {
        const float mu = coefficient.values[0];
        float tangentSquared = 0.0;
        [ForceUnroll]
        for (uint axis = 1; axis < ContactAxes; ++axis)
        {
            if (diagonal.values[axis] > 0.0)
            {
                const float tangent = residual.values[axis] * coefficient.values[axis];
                tangentSquared += tangent * tangent;
            }
        }
        const EllipticConeEvaluation cone =
            evaluateEllipticCone(residual.values[0], tangentSquared, diagonal.values[0], mu);
        if (cone.state == QuadraticConstraint)
        {
            [ForceUnroll]
            for (uint axis = 0; axis < ContactAxes; ++axis)
                if (diagonal.values[axis] > 0.0)
                    result.values[axis] = evaluateQuadratic(residual.values[axis], diagonal.values[axis]).force;
        }
        else if (cone.state == EllipticMiddleState)
        {
            result.values[0] = cone.force;
            [ForceUnroll]
            for (uint axis = 1; axis < ContactAxes; ++axis)
                if (diagonal.values[axis] > 0.0)
                    result.values[axis] = ellipticTangentForce(cone, residual.values[axis], coefficient.values[axis]);
        }
    }
    return result;
}

