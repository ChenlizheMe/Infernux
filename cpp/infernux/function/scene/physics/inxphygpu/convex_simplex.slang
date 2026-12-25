// SPDX-FileCopyrightText: 2025 The Newton Developers
// SPDX-FileCopyrightText: 2026 Infernux contributors
// SPDX-License-Identifier: Apache-2.0
// Adapted from MuJoCo Warp _src/collision_gjk.py, signed-volume distance subalgorithm.

bool sameConvexSign(float first, float second)
{
    return (first > 0.0 && second > 0.0) || (first < 0.0 && second < 0.0);
}

float2 projectConvexSegment(float3 first, float3 second, out float3 point)
{
    const float3 edge = second - first;
    const float edge2 = dot(edge, edge);
    if (edge2 > 0.0)
    {
        const float t = -dot(first, edge) / edge2;
        if (t > 0.0 && t < 1.0)
        {
            // Preserve the normal projection on long edges near the origin.
            point = cross(edge, cross(first, edge)) / edge2;
            return float2(1.0 - t, t);
        }
    }
    // Face reductions can visit an old edge in either order, including
    // a projection just beyond the first endpoint.
    const bool useFirst = dot(first, first) < dot(second, second);
    point = useFirst ? first : second;
    return useFirst ? float2(1.0, 0.0) : float2(0.0, 1.0);
}

// Form the plane from the two shorter edges. Crossing two long, almost
// equal edges can lose the separation entirely when the other two
// supports are close together. Keep the same origin for the witness fit.
uint convexPlaneBasis(float3 a, float3 b, float3 c, out float3 origin, out float3 u, out float3 v)
{
    const float3 ab = b - a, ac = c - a, bc = c - b;
    const float ab2 = dot(ab, ab), ac2 = dot(ac, ac), bc2 = dot(bc, bc);
    const uint index = bc2 >= max(ab2, ac2) ? 0u : ac2 >= ab2 ? 1u : 2u;
    origin = index == 0u ? a : index == 1u ? b : c;
    u = index == 0u ? ab : index == 1u ? bc : -ac;
    v = index == 0u ? ac : index == 1u ? -ab : -bc;
    return index;
}

float3 convexPlaneNormal(float3 a, float3 b, float3 c, out float3 origin)
{
    float3 u, v;
    convexPlaneBasis(a, b, c, origin, u, v);
    return cross(u, v);
}

bool projectConvexPlane(float3 first, float3 second, float3 third, out float3 projection)
{
    float3 origin;
    const float3 normal = convexPlaneNormal(first, second, third, origin);
    const float normal2 = dot(normal, normal);
    projection = float3(0.0);
    if (normal2 == 0.0)
        return false;
    projection = normal * (dot(normal, origin) / normal2);
    return true;
}

bool convexTriangleCoordinates(float3 first, float3 second, float3 third, float3 point, out float3 weights)
{
    float3 origin, ab, ac;
    const uint index = convexPlaneBasis(first, second, third, origin, ab, ac);
    const float3 area = cross(ab, ac);
    const float3 magnitude = abs(area);
    const uint axis = magnitude.x >= magnitude.y && magnitude.x >= magnitude.z ? 0 :
                      magnitude.y >= magnitude.z ? 1 : 2;
    weights = float3(0.0);
    if (area[axis] == 0.0)
        return false;
    const float3 delta = point - origin;
    const float weightB = cross(delta, ac)[axis] / area[axis];
    const float weightC = cross(ab, delta)[axis] / area[axis];
    const float3 local = float3(1.0 - weightB - weightC, weightB, weightC);
    weights = index == 0u ? local : index == 1u ? local.zxy : local.yzx;
    return true;
}

float3 projectConvexTriangle(float3 vertices[3], out float3 projection)
{
    float3 projected = float3(0.0);
    // Collinear supports still span a segment. Test all three finite
    // edges when there is no plane, since the third support can extend it.
    if (projectConvexPlane(vertices[0], vertices[1], vertices[2], projection))
        convexTriangleCoordinates(vertices[0], vertices[1], vertices[2], projection, projected);
    const bool3 interior = projected > float3(0.0);
    if (all(interior))
        return projected;

    float bestDistance = ConvexFarDistance;
    float3 weights = float3(0.0);
    for (uint excluded = 0; excluded < 3; ++excluded)
    {
        if (interior[excluded])
            continue;
        const uint first = excluded == 0 ? 1 : 0;
        const uint second = excluded <= 1 ? 2 : 1;
        float3 witness;
        const float2 edgeWeights = projectConvexSegment(vertices[first], vertices[second], witness);
        const float distance2 = dot(witness, witness);
        if (distance2 < bestDistance)
        {
            bestDistance = distance2;
            projection = witness;
            weights = float3(0.0);
            weights[first] = edgeWeights.x;
            weights[second] = edgeWeights.y;
        }
    }
    return weights;
}

float3 projectConvexTriangle(float3 vertices[3])
{
    float3 projection;
    return projectConvexTriangle(vertices, projection);
}

float4 projectConvexSimplex(uint count, float3 vertices[4], out float3 projection)
{
    if (count == 1u)
    {
        projection = vertices[0];
        return float4(1.0, 0.0, 0.0, 0.0);
    }
    if (count == 2u)
        return float4(projectConvexSegment(vertices[0], vertices[1], projection), 0.0, 0.0);

    // A triangle is the face opposite vertex 3. Reuse the same projection
    // kernel as the tetrahedron without accessing the missing vertex.
    projection = float3(0.0);
    bool4 interior = bool4(false);
    if (count == 4u)
    {
        const float3 a = vertices[0];
        const float3 b = vertices[1];
        const float3 c = vertices[2];
        const float3 d = vertices[3];
        const float4 cofactors = float4(-dot(b, cross(c, d)), dot(a, cross(c, d)),
                                        -dot(a, cross(b, d)), dot(a, cross(b, c)));
        const float volume = cofactors.x + cofactors.y + cofactors.z + cofactors.w;
        interior = bool4(sameConvexSign(volume, cofactors.x), sameConvexSign(volume, cofactors.y),
                         sameConvexSign(volume, cofactors.z), sameConvexSign(volume, cofactors.w));
        if (all(interior))
            return cofactors / volume;
    }

    float bestDistance = ConvexFarDistance;
    float4 weights = float4(0.0);
    [loop]
    for (uint excluded = count == 3u ? 3u : 0u; excluded < 4; ++excluded)
    {
        if (interior[excluded])
            continue;
        const uint3 indices = uint3(excluded == 0 ? 1 : 0, excluded <= 1 ? 2 : 1, excluded <= 2 ? 3 : 2);
        float3 face[3] = {vertices[indices.x], vertices[indices.y], vertices[indices.z]};
        float3 witness;
        const float3 coord = projectConvexTriangle(face, witness);
        if (count == 3u)
        {
            projection = witness;
            return float4(coord, 0.0);
        }
        const float distance2 = dot(witness, witness);
        if (distance2 < bestDistance)
        {
            bestDistance = distance2;
            projection = witness;
            weights = float4(0.0);
            weights[indices.x] = coord.x;
            weights[indices.y] = coord.y;
            weights[indices.z] = coord.z;
        }
    }
    return weights;
}
