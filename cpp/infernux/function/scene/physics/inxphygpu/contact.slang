// SPDX-FileCopyrightText: 2025 The Newton Developers
// SPDX-FileCopyrightText: 2026 Infernux contributors
// SPDX-License-Identifier: Apache-2.0
// Slang contact layout for MuJoCo Warp collision and constraint stages.

static const uint ContactConstraint = 1;
static const uint ContactSensor = 2;
static const uint ContactProximity = 4;
static const uint ContactManifoldSupport = 8; // First touching constraint emitted for the geometry pair.

struct Contact
{
    float4 positionDistance;
    float4 normalMargin;
    float4 tangentAdhesion;
    float4 bitangent; // Contact-plane axis and the touching skin used by the narrow phase (metres).
    float4 reference;
    float4 impedance;
    float4 friction;
    float4 extra; // Impedance power, fifth friction, restitution, minimum restitution speed.
    uint4 geometry; // first geometry, second geometry, contact dimension, flags
    uint4 identity; // per-pair contact ordinal, sensor id, first subshape, second subshape
};

float contactFriction(Contact contact, uint axis)
{
    return axis < 4 ? contact.friction[axis] : contact.extra.y;
}

uint contactConstraintRows(Contact contact, bool elliptic)
{
    const uint dimension = contact.geometry.z;
    return elliptic || dimension == 1 ? dimension : 2 * (dimension - 1);
}

// The shared geometry prefix points into the per-world welded-body records.
uint4 contactBodyTopology(StructuredBuffer<uint4> topology, uint world, uint geometry, uint ng, uint nb)
{
    uint rows, elementBytes;
    topology.GetDimensions(rows, elementBytes);
    const uint count = ng + nb;
    const uint base = rows == count ? 0u : world * count;
    return topology[base + ng + topology[geometry].x];
}

uint nextContactDof(uint first, uint second)
{
    const uint end = 0xffffffffu;
    return first == end ? second : (second == end ? first : max(first, second));
}
