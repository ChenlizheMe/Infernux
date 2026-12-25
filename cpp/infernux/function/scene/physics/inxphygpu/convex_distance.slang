// SPDX-FileCopyrightText: 2025 The Newton Developers
// SPDX-FileCopyrightText: 2026 Infernux contributors
// SPDX-License-Identifier: Apache-2.0
// Adapted from MuJoCo Warp _src/collision_gjk.py, gjk and gjk_phase.

#include "convex_support.slang"

static const float ConvexFarDistance = 1.0e30;

#include "convex_simplex.slang"

struct ConvexSimplexVertex
{
    float3 first;
    float3 second;
    int2 indices;
};

struct ConvexDistance
{
    ConvexSimplexVertex simplex[4];
    float3 first;
    float3 second;
    float3 outward; // Unit direction of the closest Minkowski point.
    float distance;
    uint count;
    bool separated;
};

bool convexDiscreteGeometry(ConvexGeometry geometry)
{
    return geometry.margin == 0.0 && (geometry.shape.type.x == GeomBox || geometry.shape.type.x == GeomMesh ||
                                     geometry.shape.type.x == GeomHeightfield || geometry.shape.type.x == GeomTriangle);
}

bool convexFaceGeometry(uint kind)
{
    return kind == GeomBox || kind == GeomMesh || kind == GeomCylinder || kind == GeomTriangle;
}

float3 tuneConvexDirection(float3 direction, float norm, float3 simplex[4], uint count, out float3 search)
{
    const float3 unitDirection = direction / norm;
    search = direction;
    if (count == 2)
    {
        const float3 edge = simplex[1] - simplex[0];
        const float edge2 = dot(edge, edge);
        if (edge2 > MinValue * MinValue)
        {
            const float3 adjusted = unitDirection - (dot(unitDirection, edge) / edge2) * edge;
            const float adjustedNorm = length(adjusted);
            if (adjustedNorm <= MinValue)
                return adjusted;
            const float3 unit = adjusted / adjustedNorm;
            search = unit * norm;
            return unit;
        }
    }
    else if (count == 3)
    {
        float3 origin;
        const float3 normal = convexPlaneNormal(simplex[0], simplex[1], simplex[2], origin);
        const float normalLength = length(normal);
        if (normalLength > MinValue)
        {
            const float3 unit = normal * (convexSign(dot(unitDirection, normal)) / normalLength);
            search = unit * norm;
            return unit;
        }
    }
    return unitDirection;
}

ConvexDistance gjkDistance<let TriangleFirst : bool = false>(inout ConvexGeometry first, inout ConvexGeometry second, float tolerance,
                           float cutoff, uint iterations, StructuredBuffer<uint4> model, bool seedCoincident = false)
{
    const bool discrete = convexDiscreteGeometry(first) && convexDiscreteGeometry(second);
    const float gapTolerance = discrete ? 0.0 : 0.5 * tolerance * tolerance;
    const float minNorm = discrete ? MinValue : tolerance;
    float3 direction = first.frame.position.xyz - second.frame.position.xyz;
    if (seedCoincident && all(direction == 0.0))
    {
        const float3 axis = float3(1.0, 0.0, 0.0);
        direction = firstConvexSupport<TriangleFirst>(first, -axis, model).point - convexSupport(second, axis, model).point;
    }
    float norm = length(direction);
    float previousNorm = 0.0;
    float4 weights = float4(1.0, 0.0, 0.0, 0.0);
    float3 simplex[4];
    ConvexDistance result;
    result.count = 0;
    for (uint step = 0; step < iterations; ++step)
    {
        if (norm < minNorm || abs(previousNorm - norm) < MinValue)
            break;
        float3 search = direction;
        float3 supportDirection = direction / norm;
        if (discrete && norm < 1.0e-4)
            supportDirection = tuneConvexDirection(direction, norm, simplex, result.count, search);
        const ConvexSupportPoint a = firstConvexSupport<TriangleFirst>(first, -supportDirection, model);
        const ConvexSupportPoint b = convexSupport(second, supportDirection, model);
        first.cachedVertex = a.cachedVertex;
        second.cachedVertex = b.cachedVertex;
        const uint next = result.count;
        result.simplex[next] = {a.point, b.point, int2(a.vertex, b.vertex)};
        simplex[next] = a.point - b.point;

        // Frank–Wolfe gap and the support-plane lower bound use the searched direction.
        if (dot(search, search - simplex[next]) < gapTolerance)
            break;
        const float lower = dot(search, simplex[next]);
        if (lower > 0.0 && (cutoff == 0.0 || (cutoff < ConvexFarDistance && lower >= cutoff * norm)))
        {
            result.count = 0;
            result.first = float3(0.0);
            result.second = float3(0.0);
            result.outward = float3(0.0);
            result.distance = ConvexFarDistance;
            result.separated = true;
            return result;
        }

        float3 closest;
        const float4 candidate = projectConvexSimplex(next + 1, simplex, closest);
        // The enlarged simplex contains the old one. Leaving the skin
        // means a degenerate reduction lost its nearest feature. Retain
        // both its projection and its barycentric witnesses together.
        if (next != 0u && norm <= tolerance && dot(closest, closest) > tolerance * tolerance)
            break;
        weights = candidate;
        result.count = 0;
        for (uint i = 0; i <= next; ++i)
        {
            if (weights[i] == 0.0)
                continue;
            const uint index = result.count++;
            result.simplex[index] = result.simplex[i];
            simplex[index] = simplex[i];
            weights[index] = weights[i];
        }
        if (result.count == 0)
            break;
        direction = closest;
        previousNorm = step == 0 ? 0.0 : norm;
        norm = length(direction);
        if (result.count == 4)
            break;
    }

    result.first = result.count == 0 ? first.frame.position.xyz : float3(0.0);
    result.second = result.count == 0 ? second.frame.position.xyz : float3(0.0);
    for (uint i = 0; i < result.count; ++i)
    {
        result.first += weights[i] * result.simplex[i].first;
        result.second += weights[i] * result.simplex[i].second;
    }
    result.separated = false;
    result.outward = float3(0.0);
    if (norm > 0.0)
    {
        const float3 unitDirection = direction / norm;
        result.outward = unitDirection;
        const ConvexSupportPoint a = firstConvexSupport<TriangleFirst>(first, -unitDirection, model);
        const ConvexSupportPoint b = convexSupport(second, unitDirection, model);
        result.separated = dot(direction, a.point - b.point) > 0.0;
    }
    result.distance = result.count == 4 && !result.separated ? 0.0 : norm;
    return result;
}

float shrinkConvexGeometry(inout ConvexGeometry geometry, bool polygonalPair)
{
    const uint kind = geometry.shape.type.x;
    if (kind == GeomSphere || kind == GeomCapsule)
    {
        const float thickness = geometry.shape.size.x + 0.5 * geometry.margin;
        geometry.shape.size.x = 0.0;
        geometry.margin = 0.0;
        return thickness;
    }
    if (polygonalPair)
    {
        const float thickness = 0.5 * geometry.margin;
        geometry.margin = 0.0;
        return thickness;
    }
    return 0.0;
}

// Use frames rebased to the first shape's origin, including for the EPA consumer.
ConvexDistance convexDistancePhase<let TriangleFirst : bool = false>(inout ConvexGeometry first, inout ConvexGeometry second, float tolerance,
                                   float cutoff, uint iterations, StructuredBuffer<uint4> model,
                                   out bool needsPenetration, bool seedCoincident = false,
                                   float overlapLimit = 0.0)
{
    needsPenetration = false;
    ConvexGeometry coreA = first;
    ConvexGeometry coreB = second;
    float inflateA = 0.0, inflateB = 0.0;
    if (first.margin > 0.0 || second.margin > 0.0 || first.shape.type.x <= GeomCapsule ||
        second.shape.type.x <= GeomCapsule)
    {
        const bool faceA = convexFaceGeometry(first.shape.type.x);
        const bool faceB = convexFaceGeometry(second.shape.type.x);
        const bool polygonalPair = (faceA && (faceB || second.shape.type.x == GeomCapsule)) ||
                                   (faceB && first.shape.type.x == GeomCapsule);
        inflateA = shrinkConvexGeometry(coreA, polygonalPair);
        inflateB = shrinkConvexGeometry(coreB, polygonalPair);
    }

    // Core and full shapes share the same simplex workspace. Only an
    // inconclusive core query needs the second pass, starting with the
    // vertex hints produced by the first.
    const float thickness = inflateA + inflateB;
    ConvexDistance result;
    [loop]
    for (uint phase = thickness > 0.0 ? 0u : 1u; phase < 2u; ++phase)
    {
        const bool core = phase == 0u;
        ConvexGeometry a = core ? coreA : first;
        ConvexGeometry b = core ? coreB : second;
        result = gjkDistance<TriangleFirst>(a, b, tolerance, core ? cutoff + thickness : cutoff, iterations,
                                            model, !core && seedCoincident);
        first.cachedVertex = a.cachedVertex;
        second.cachedVertex = b.cachedVertex;
        if (!core)
            break;

        // A pair of points in the two unrounded cores bounds the
        // separation from above. With enough skin this proves an
        // initial overlap even if the simplex has no stable normal.
        // Queries requiring a penetration witness still run full GJK.
        if (overlapLimit > 0.0 && thickness > overlapLimit && result.count != 0u && result.distance <= tolerance)
        {
            const float upper = length(result.first - result.second) - thickness;
            if (upper < -overlapLimit)
            {
                result.distance = upper;
                return result;
            }
        }
        if (result.distance > tolerance)
        {
            if (result.distance < ConvexFarDistance)
            {
                result.first -= inflateA * result.outward;
                result.second += inflateB * result.outward;
                result.distance -= thickness;
            }
            return result;
        }
    }
    needsPenetration = result.distance <= tolerance && result.count >= 2 && !result.separated;
    return result;
}
