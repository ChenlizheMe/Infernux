// SPDX-FileCopyrightText: 2025 The Newton Developers
// SPDX-FileCopyrightText: 2026 Infernux contributors
// SPDX-License-Identifier: Apache-2.0
// Slang adaptation of MuJoCo Warp _src/collision_{core,primitive,primitive_core}.py.

#include "contact.slang"
#include "collision_candidate.slang"

static const float MinFriction = 1.0e-5;
static const uint UseConvexBoxes = 1;
static const uint UseConvexMulticontact = 2;

struct ContactMaterial
{
    float4 parameters; // margin, gap, solmix, adhesion
    float4 reference; // solref, solreffriction
    float4 impedance;
    float4 friction;
    float4 extra; // fifth solimp, fifth friction, restitution
    int4 dimensions; // contact dimension, priority, scene friction and restitution combines (enum + 1)
};

struct ContactBasis
{
    float3 normal;
    float3 tangent;
    float3 bitangent;
};

// First record: geom count, candidates per world, contacts per world, batch convex worker capacity.
// Second record: flags, minimum restitution speed as float bits, world count, material rows/world (zero=shared).
[[vk::binding(0, 0)]] StructuredBuffer<uint4> contactSettings;
[[vk::binding(1, 0)]] StructuredBuffer<CartesianFrame> geometryFrames;
[[vk::binding(2, 0)]] StructuredBuffer<CollisionShape> shapes;
[[vk::binding(3, 0)]] StructuredBuffer<uint4> collisionPair;
[[vk::binding(4, 0)]] RWStructuredBuffer<uint> candidateOffsets;
[[vk::binding(5, 0)]] StructuredBuffer<ContactMaterial> materials;
[[vk::binding(6, 0)]] RWStructuredBuffer<Contact> contacts;
[[vk::binding(7, 0)]] RWStructuredBuffer<Atomic<uint>> contactCount;

uint collisionWorkCount()
{
    return candidateOffsets[contactSettings[1].z];
}

CollisionCandidate collisionCandidate(uint item, uint capacity)
{
    // The prefix describes the packed work. Each world's storage keeps its fixed stride.
    uint lo = 0;
    uint hi = contactSettings[1].z - 1;
    while (lo < hi)
    {
        const uint middle = lo + (hi - lo) / 2;
        if (item < candidateOffsets[middle + 1])
            hi = middle;
        else
            lo = middle + 1;
    }
    const uint4 pair = collisionPair[lo * capacity + (item - candidateOffsets[lo])];
    return {pair.x, pair.y, pair.z, pair.w, lo};
}

float3 basisReference(float3 normal)
{
    return abs(normal.y) < 0.5 ? float3(0, 1, 0) : float3(0, 0, 1);
}

// Shortest-arc frame from +Y. The south-pole limit depends on the approach
// direction, so only the exact pole uses a fixed frame. In the southern
// hemisphere, 1+y loses relative precision; (1-y) times normalized xz products
// is the same rotation without that cancellation or an unbounded reciprocal.
ContactBasis makeBasis(float3 normal)
{
    normal = normalize(normal);
    float xx, xz, zz;
    if (normal.y < 0.0)
    {
        const float radialScale = max(abs(normal.x), abs(normal.z));
        if (radialScale == 0.0)
            return {normal, float3(-1.0, 0.0, 0.0), float3(0.0, 0.0, -1.0)};
        const float2 scaled = normal.xz / radialScale;
        const float2 radial = scaled * rsqrt(dot(scaled, scaled));
        const float scale = 1.0 - normal.y;
        xx = scale * radial.x * radial.x;
        xz = scale * radial.x * radial.y;
        zz = scale * radial.y * radial.y;
    }
    else
    {
        const float k = 1.0 / (1.0 + normal.y);
        xx = normal.x * normal.x * k;
        xz = normal.x * normal.z * k;
        zz = normal.z * normal.z * k;
    }
    return {normal, float3(1.0 - xx, -normal.x, -xz), float3(xz, normal.z, zz - 1.0)};
}

float combineSceneSurface(float a, float b, int mode)
{
    switch (mode)
    {
    case 2: return min(a, b);
    case 3: return a * b;
    case 4: return max(a, b);
    default: return 0.5 * (a + b);
    }
}

ContactMaterial worldMaterial(uint world, uint row, uint stride)
{
    return materials[world * stride + row];
}

float2 resolveMaterialMarginGap(uint world, uint4 pair, uint geomCount, uint stride)
{
    const int explicitPair = asint(pair.z);
    if (explicitPair >= 0)
        return materials[world * stride + geomCount + uint(explicitPair)].parameters.xy;
    const uint base = world * stride;
    float2 mg = materials[base + pair.x].parameters.xy + materials[base + pair.y].parameters.xy;
    if (explicitPair == OverlapTrigger && materials[base + pair.x].dimensions.z != 0)
        mg.y = 0.0;
    return mg;
}

ContactMaterial resolveMaterial(uint world, uint4 pair, uint geomCount, uint stride)
{
    const int explicitPair = asint(pair.z);
    if (explicitPair >= 0)
        return worldMaterial(world, geomCount + uint(explicitPair), stride);

    const ContactMaterial a = worldMaterial(world, pair.x, stride);
    const ContactMaterial b = worldMaterial(world, pair.y, stride);
    const float wa = a.parameters.z;
    const float wb = b.parameters.z;
    float weight = 0.5;
    if (wa >= MinValue || wb >= MinValue)
        weight = wa < MinValue ? 0.0 : (wb < MinValue ? 1.0 : wa / (wa + wb));
    int dim = max(a.dimensions.x, b.dimensions.x);
    float3 friction = max(a.friction.xyz, b.friction.xyz);
    float adhesion = a.parameters.w + b.parameters.w;
    if (a.dimensions.y != b.dimensions.y)
    {
        const ContactMaterial preferred = a.dimensions.y > b.dimensions.y ? a : b;
        weight = a.dimensions.y > b.dimensions.y ? 1.0 : 0.0;
        dim = preferred.dimensions.x;
        friction = preferred.friction.xyz;
        adhesion = preferred.parameters.w;
    }

    ContactMaterial result;
    float restitution = 0.0;
    const bool sceneSurface = a.dimensions.z != 0;
    if (sceneSurface)
    {
        friction.x = combineSceneSurface(a.friction.x, b.friction.x, max(a.dimensions.z, b.dimensions.z));
        restitution = combineSceneSurface(a.extra.z, b.extra.z, max(a.dimensions.w, b.dimensions.w));
        if (friction.x == 0.0)
            dim = 1;
    }
    result.dimensions = int4(dim, 0, int(sceneSurface), 0);
    result.parameters = float4(a.parameters.xy + b.parameters.xy, 0.0, adhesion);
    if (sceneSurface && explicitPair == OverlapTrigger)
        result.parameters.y = 0.0;
    const float2 reference = a.reference.x > 0.0 && b.reference.x > 0.0 ?
                                 lerp(b.reference.xy, a.reference.xy, weight) : min(a.reference.xy, b.reference.xy);
    result.reference = float4(reference, 0.0, 0.0);
    result.impedance = lerp(b.impedance, a.impedance, weight);
    result.friction = float4(friction.x, friction.x, friction.y, friction.z);
    result.extra = float4(lerp(b.extra.x, a.extra.x, weight), friction.z, restitution, 0.0);
    return result;
}

void writeContact(uint world, uint4 pair, uint ordinal, float distance, float3 point, ContactBasis basis,
                  ContactMaterial material, uint capacity, inout bool emittedSupport,
                  uint secondSubShape = NoIndex, float predictionPadding = 0.0)
{
    const float margin = material.parameters.x;
    const bool detected = distance < margin + material.parameters.y + predictionPadding;
    const bool solid = asint(pair.z) >= -1;
    // Scene gaps constrain next-step closing speed without treating separated surfaces as touching.
    const float skin = material.dimensions.z != 0 ? min(material.parameters.y, 1.0e-4f) : 0.0;
    const bool proximity = solid && detected && material.dimensions.z != 0 && distance > margin + skin;
    const bool constraint = solid && detected;
    const bool sensor = asint(pair.w) >= 0 && (asint(pair.z) != OverlapTrigger || detected);
    if (!constraint && !sensor && !proximity)
        return;

    const uint slot = contactCount[world].add(1u);
    if (slot >= capacity)
        return;
    const uint dim = proximity || (material.parameters.w != 0.0 && distance >= margin) ?
                         1u : uint(material.dimensions.x);
    Contact contact;
    contact.positionDistance = float4(point, distance);
    contact.normalMargin = float4(basis.normal, margin);
    contact.tangentAdhesion = float4(basis.tangent, material.parameters.w);
    contact.bitangent = float4(basis.bitangent, skin);
    contact.reference = material.reference;
    contact.impedance = material.impedance;
    contact.friction = max(material.friction, float4(MinFriction));
    const float minimumRestitutionSpeed = material.extra.z > 0.0 ? asfloat(contactSettings[1].y) : 0.0;
    contact.extra = float4(material.extra.x, max(material.extra.y, MinFriction), material.extra.z, minimumRestitutionSpeed);
    const bool firstSupport = constraint && !proximity && !emittedSupport;
    emittedSupport = emittedSupport || firstSupport;
    const uint flags = (constraint ? ContactConstraint : 0u) | (sensor ? ContactSensor : 0u) |
                       (proximity ? ContactProximity : 0u) | (firstSupport ? ContactManifoldSupport : 0u);
    contact.geometry = uint4(pair.xy, dim, flags);
    contact.identity = uint4(ordinal, pair.w, NoIndex, secondSubShape);
    contacts[world * capacity + slot] = contact;
}
