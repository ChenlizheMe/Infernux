// SPDX-FileCopyrightText: 2025 The Newton Developers
// SPDX-FileCopyrightText: 2026 Infernux contributors
// SPDX-License-Identifier: Apache-2.0
// Adapted from MuJoCo Warp _src/collision_primitive_core.py, box_box.

static const uint MaxBoxVertices = 8;
static const float BoxSeparationEpsilon = 1.0e-6;
static const float BoxParallelEpsilon = 1.0e-7;
static const float BoxSupportEpsilon = 1.0e-5;
static const float BoxDuplicateEpsilon = 1.0e-10;
static const float BoxEdgeBias = 1.0e-6;

struct BoxManifold
{
    float3 normal;
    float4 points[4]; // World position and signed distance for at most four selected vertices.
    uint count;
};

struct BoxPolygon
{
    float3 vertices[MaxBoxVertices]; // reference plane coordinates and signed depth
    uint count;
};

float3 matrixColumn(float3x3 matrix, uint column)
{
    return float3(matrix[0][column], matrix[1][column], matrix[2][column]);
}

BoxPolygon clipBoxPolygon(BoxPolygon source, uint coordinate, float sign, float limit)
{
    BoxPolygon clipped;
    clipped.count = 0;
    for (uint i = 0; i < source.count; ++i)
    {
        const float3 p = source.vertices[i];
        const float3 q = source.vertices[i + 1 == source.count ? 0 : i + 1];
        const float dp = sign * p[coordinate] - limit;
        const float dq = sign * q[coordinate] - limit;
        if (dp <= 0.0 && clipped.count < MaxBoxVertices)
            clipped.vertices[clipped.count++] = p;
        const bool crosses = (dp < 0.0 && dq > 0.0) || (dp > 0.0 && dq < 0.0);
        if (crosses && clipped.count < MaxBoxVertices)
            clipped.vertices[clipped.count++] = p + (dp / (dp - dq)) * (q - p);
    }
    return clipped;
}

BoxManifold boxFaceManifold(CartesianFrame reference, float3 referenceExtent, float3 incidentExtent,
                           float3 incidentCenter, float3x3 incidentAxes, uint axis, bool referenceIsFirst,
                           float margin)
{
    const float sign = incidentCenter[axis] >= 0.0 ? 1.0 : -1.0;
    uint face = 0;
    for (uint i = 1; i < 3; ++i)
    {
        if (abs(incidentAxes[axis][i]) > abs(incidentAxes[axis][face]))
            face = i;
    }
    const float side = sign * incidentAxes[axis][face] > 0.0 ? -1.0 : 1.0;
    const uint x = (axis + 1) % 3;
    const uint y = (axis + 2) % 3;
    const uint u = (face + 1) % 3;
    const uint v = (face + 2) % 3;

    float3 center = incidentCenter + side * incidentExtent[face] * matrixColumn(incidentAxes, face);
    float3 spanU = incidentExtent[u] * matrixColumn(incidentAxes, u);
    float3 spanV = incidentExtent[v] * matrixColumn(incidentAxes, v);
    center = float3(center[x], center[y], sign * center[axis] - referenceExtent[axis]);
    spanU = float3(spanU[x], spanU[y], sign * spanU[axis]);
    spanV = float3(spanV[x], spanV[y], sign * spanV[axis]);

    BoxPolygon poly;
    poly.count = 4;
    poly.vertices[0] = center + spanU + spanV;
    poly.vertices[1] = center - spanU + spanV;
    poly.vertices[2] = center - spanU - spanV;
    poly.vertices[3] = center + spanU - spanV;
    // Preserve the signed X, then signed Y clip order and reuse the
    // two polygons rather than spilling four copies per contact.
    [loop]
    for (uint plane = 0; plane < 4; ++plane)
        poly = clipBoxPolygon(poly, plane >> 1, (plane & 1u) == 0 ? 1.0 : -1.0,
                              plane < 2 ? referenceExtent[x] : referenceExtent[y]);

    BoxManifold manifold;
    manifold.count = 0;
    manifold.normal = (referenceIsFirst ? sign : -sign) * frameAxis(reference, axis);
    // Keep the accepted prefix in the polygon. The write position never passes the reader.
    uint candidateCount = 0;
    const float2 faceExtent = float2(referenceExtent[x], referenceExtent[y]);
    const float duplicateRadius2 = BoxDuplicateEpsilon * dot(faceExtent, faceExtent);
    for (uint i = 0; i < poly.count; ++i)
    {
        const float3 vertex = poly.vertices[i];
        if (vertex.z > margin)
            continue;
        bool duplicate = false;
        for (uint j = 0; j < candidateCount; ++j)
        {
            const float2 delta = poly.vertices[j].xy - vertex.xy;
            if (dot(delta, delta) < duplicateRadius2)
            {
                duplicate = true;
                break;
            }
        }
        if (!duplicate)
            poly.vertices[candidateCount++] = vertex;
    }

    uint selected = 0xfu;
    if (candidateCount > 4)
    {
        // Retain at most 4 extreme support points (deepest + maximal area quad)
        // to bound per-face solver rows without losing rotational support torque.
        uint p0 = 0;
        for (uint i = 1; i < candidateCount; ++i)
            if (poly.vertices[i].z < poly.vertices[p0].z)
                p0 = i;
        uint p1 = p0;
        float bestDist2 = -1.0;
        for (uint i = 0; i < candidateCount; ++i)
        {
            const float2 d = poly.vertices[i].xy - poly.vertices[p0].xy;
            const float dist2 = dot(d, d);
            if (dist2 > bestDist2)
            {
                bestDist2 = dist2;
                p1 = i;
            }
        }
        const float2 e01 = poly.vertices[p1].xy - poly.vertices[p0].xy;
        uint p2 = p0;
        float bestArea = -1.0;
        for (uint i = 0; i < candidateCount; ++i)
        {
            if (i == p0 || i == p1)
                continue;
            const float2 d = poly.vertices[i].xy - poly.vertices[p0].xy;
            const float area = abs(e01.x * d.y - e01.y * d.x);
            if (area > bestArea)
            {
                bestArea = area;
                p2 = i;
            }
        }
        const float2 d2 = poly.vertices[p2].xy - poly.vertices[p0].xy;
        const float sign2 = e01.x * d2.y - e01.y * d2.x;
        uint p3 = p0;
        float bestOpposite = -1.0;
        for (uint i = 0; i < candidateCount; ++i)
        {
            if (i == p0 || i == p1 || i == p2)
                continue;
            const float2 d = poly.vertices[i].xy - poly.vertices[p0].xy;
            const float signedArea = e01.x * d.y - e01.y * d.x;
            if (signedArea * sign2 < 0.0 && abs(signedArea) > bestOpposite)
            {
                bestOpposite = abs(signedArea);
                p3 = i;
            }
        }
        if (bestOpposite < 0.0)
        {
            float bestFallback = -1.0;
            for (uint i = 0; i < candidateCount; ++i)
            {
                if (i == p0 || i == p1 || i == p2)
                    continue;
                const float2 a = poly.vertices[i].xy - poly.vertices[p0].xy;
                const float2 b = poly.vertices[i].xy - poly.vertices[p1].xy;
                const float2 c = poly.vertices[i].xy - poly.vertices[p2].xy;
                const float minDist2 = min(dot(a, a), min(dot(b, b), dot(c, c)));
                if (minDist2 > bestFallback)
                {
                    bestFallback = minDist2;
                    p3 = i;
                }
            }
        }
        selected = (1u << p0) | (1u << p1) | (1u << p2) | (1u << p3);
    }

    // Emit in original polygon winding order for stable ordinal keys.
    for (uint i = 0; i < candidateCount; ++i)
    {
        if ((selected & (1u << i)) == 0)
            continue;
        const float3 vertex = poly.vertices[i];
        float3 position;
        position[x] = vertex.x;
        position[y] = vertex.y;
        position[axis] = sign * (referenceExtent[axis] + 0.5 * vertex.z);
        manifold.points[manifold.count++] =
            float4(reference.position.xyz + rotatePoint(reference, position), vertex.z);
    }
    return manifold;
}

BoxManifold boxEdgeManifold(CartesianFrame first, float3 extentA, float3 extentB, float3 centerB,
                           float3x3 axesB, uint edgeA, uint edgeB, float3 axis, float tolerance)
{
    axis = dot(axis, centerB) < 0.0 ? -axis : axis;
    const float3 axisB = mul(axis, axesB);
    const uint a1 = (edgeA + 1) % 3;
    const uint a2 = (edgeA + 2) % 3;
    const uint b1 = (edgeB + 1) % 3;
    const uint b2 = (edgeB + 2) % 3;
    const uint ambA = abs(axis[a1]) < BoxSupportEpsilon ? a1 : (abs(axis[a2]) < BoxSupportEpsilon ? a2 : 3);
    const uint ambB = abs(axisB[b1]) < BoxSupportEpsilon ? b1 : (abs(axisB[b2]) < BoxSupportEpsilon ? b2 : 3);

    float3 supportA = float3(0.0);
    supportA[a1] = axis[a1] >= 0.0 ? extentA[a1] : -extentA[a1];
    supportA[a2] = axis[a2] >= 0.0 ? extentA[a2] : -extentA[a2];
    float3 supportB = float3(0.0);
    supportB[b1] = axisB[b1] >= 0.0 ? -extentB[b1] : extentB[b1];
    supportB[b2] = axisB[b2] >= 0.0 ? -extentB[b2] : extentB[b2];
    const float3 directionB = matrixColumn(axesB, edgeB);
    const float angle = directionB[edgeA];
    const float determinant = 1.0 - angle * angle;
    const float halfA = extentA[edgeA];
    const float halfB = extentB[edgeB];
    float best = 1.0e38;
    float3 bestA = float3(0.0);
    float3 bestB = float3(0.0);
    float tieWeight = 0.0;
    for (uint i = 0; i < (ambA < 3 ? 2u : 1u); ++i)
    {
        float3 cornerA = supportA;
        if (i != 0)
            cornerA[ambA] = -cornerA[ambA];
        for (uint j = 0; j < (ambB < 3 ? 2u : 1u); ++j)
        {
            float3 localB = supportB;
            if (j != 0)
                localB[ambB] = -localB[ambB];
            const float3 cornerB = mul(axesB, localB) + centerB;
            const float3 delta = cornerB - cornerA;
            const float projectedA = delta[edgeA];
            const float projectedB = dot(directionB, delta);
            const float s = clamp(determinant >= MinValue ? (projectedA - angle * projectedB) / determinant : 0.0,
                                  -halfA, halfA);
            const float t = clamp(angle * s - projectedB, -halfB, halfB);
            float3 witnessA = cornerA;
            witnessA[edgeA] = clamp(projectedA + angle * t, -halfA, halfA);
            const float3 witnessB = cornerB + directionB * t;
            const float3 gap = witnessB - witnessA;
            const float gap2 = dot(gap, gap);
            const float tieTol = 1.0e-7 * max(1.0, min(best, gap2));
            if (gap2 + tieTol < best)
            {
                best = gap2;
                bestA = witnessA;
                bestB = witnessB;
                tieWeight = 1.0;
            }
            else if (abs(gap2 - best) <= tieTol)
            {
                tieWeight += 1.0;
                bestA += (witnessA - bestA) / tieWeight;
                bestB += (witnessB - bestB) / tieWeight;
            }
        }
    }

    BoxManifold manifold;
    const float distance = dot(bestB - bestA, axis);
    manifold.count = 0;
    if (distance <= tolerance)
    {
        manifold.count = 1;
        manifold.points[0] = float4(first.position.xyz + rotatePoint(first, 0.5 * (bestA + bestB)), distance);
        manifold.normal = rotatePoint(first, axis);
    }
    return manifold;
}

BoxManifold boxBoxContact(CartesianFrame first, float3 extentA, CartesianFrame second, float3 extentB, float margin)
{
    BoxManifold empty;
    empty.count = 0;
    const float3 displacement = second.position.xyz - first.position.xyz;
    const float3 centerB = inverseRotatePoint(first, displacement);
    const float3 centerA = inverseRotatePoint(second, -displacement);
    const float3x3 axesB = transpose(float3x3(inverseRotatePoint(first, frameAxis(second, 0)),
                                              inverseRotatePoint(first, frameAxis(second, 1)),
                                              inverseRotatePoint(first, frameAxis(second, 2))));
    const float tolerance = margin + BoxSeparationEpsilon * dot(extentA + extentB, float3(1.0));

    // Test face axes in reference order with deterministic tie-breaking hysteresis
    // toward the first box so parallel faces do not flip reference ownership across steps.
    float best = -1.0e38;
    uint face = 0;
    for (uint i = 0; i < 6; ++i)
    {
        const uint axis = i % 3;
        const float separation = i < 3 ? abs(centerB[axis]) - extentA[axis] - dot(abs(axesB[axis]), extentB) :
                                  abs(centerA[axis]) - extentB[axis] - dot(abs(matrixColumn(axesB, axis)), extentA);
        if (separation > tolerance)
            return empty;
        const float hysteresis = i >= 3 ? (1.0e-5 * min(extentA[axis], extentB[axis]) + 1.0e-5 * abs(separation)) : 0.0;
        if (separation - hysteresis > best)
        {
            best = separation;
            face = i;
        }
    }

    const float faceSeparation = best;
    uint2 edge = uint2(0);
    float3 edgeAxis = float3(0.0);
    bool edgeWon = false;
    for (uint i = 0; i < 3; ++i)
    {
        const uint i1 = (i + 1) % 3;
        const uint i2 = (i + 2) % 3;
        for (uint j = 0; j < 3; ++j)
        {
            float2 axis = float2(-axesB[i2][j], axesB[i1][j]);
            const float norm2 = dot(axis, axis);
            if (norm2 < BoxParallelEpsilon)
                continue;
            axis /= sqrt(norm2);
            const uint j1 = (j + 1) % 3;
            const uint j2 = (j + 2) % 3;
            const float radiusA = extentA[i1] * abs(axis.x) + extentA[i2] * abs(axis.y);
            const float radiusB = extentB[j1] * abs(axis.x * axesB[i1][j1] + axis.y * axesB[i2][j1]) +
                                  extentB[j2] * abs(axis.x * axesB[i1][j2] + axis.y * axesB[i2][j2]);
            const float separation = abs(axis.x * centerB[i1] + axis.y * centerB[i2]) - radiusA - radiusB;
            if (separation > tolerance)
                return empty;
            if (separation - BoxEdgeBias * abs(separation) > best && separation > faceSeparation)
            {
                best = separation;
                edge = uint2(i, j);
                edgeAxis = float3(0.0);
                edgeAxis[i1] = axis.x;
                edgeAxis[i2] = axis.y;
                edgeWon = true;
            }
        }
    }
    if (edgeWon)
    {
        // A nearly parallel face can preserve both endpoints of the supporting edge.
        const float3 edgeAxisB = abs(mul(edgeAxis, axesB));
        const float3 absEdgeA = abs(edgeAxis);
        const float maxFaceAlignment = max(max(absEdgeA.x, max(absEdgeA.y, absEdgeA.z)),
                                           max(edgeAxisB.x, max(edgeAxisB.y, edgeAxisB.z)));
        const float minExtent = min(min(extentA.x, extentA.y),
                                    min(extentA.z, min(extentB.x, min(extentB.y, extentB.z))));
        const float facePreference = 0.05 * abs(faceSeparation) + 0.01 * minExtent;
        if (maxFaceAlignment > 0.966)
        {
            // Use the face aligned with the winning edge axis. A different face
            // can be nearly as shallow on its own axis but clip away the support.
            float alignment = face < 3u ? absEdgeA[face] : edgeAxisB[face - 3u];
            [unroll]
            for (uint axis = 0u; axis < 6u; ++axis)
            {
                const float score = axis < 3u ? absEdgeA[axis] : edgeAxisB[axis - 3u];
                if (score > alignment)
                {
                    alignment = score;
                    face = axis;
                }
            }
        }
        else if (best > faceSeparation + facePreference)
            return boxEdgeManifold(first, extentA, extentB, centerB, axesB, edge.x, edge.y, edgeAxis, tolerance);
    }

    // Choose the reference frame before clipping. Slang inlines the entire
    // polygon and witness search at every call site, including inside CCD.
    const bool referenceA = face < 3;
    return boxFaceManifold(referenceA ? first : second, referenceA ? extentA : extentB,
                           referenceA ? extentB : extentA, referenceA ? centerB : centerA,
                           referenceA ? axesB : transpose(axesB), referenceA ? face : face - 3, referenceA, margin);
}
