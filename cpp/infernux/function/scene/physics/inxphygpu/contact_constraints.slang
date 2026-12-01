// SPDX-FileCopyrightText: 2025 The Newton Developers
// SPDX-FileCopyrightText: 2026 Infernux contributors
// SPDX-License-Identifier: Apache-2.0
// Slang adaptation of MuJoCo Warp _src/constraint.py rigid contact rows.

#include "model.slang"
#include "contact.slang"
#include "constraint_data.slang"
#include "constraint_parameters.slang"
#include "constraint_stream.slang"
#include "constraint_transpose.slang"
#include "solver_worlds.slang"
#include "prescribed_motion.slang"
#include "scene_motion.slang"
#include "contact_row_dispatch.slang"
#include "contact_work.slang"

static const uint MaxContactRows = 10; // Six contact axes in a pyramidal cone.

[[vk::binding(1, 0)]] StructuredBuffer<Contact> contacts;
[[vk::binding(2, 0)]] RWStructuredBuffer<Atomic<uint>> contactCount;
[[vk::binding(3, 0)]] StructuredBuffer<uint4> topology;
[[vk::binding(4, 0)]] StructuredBuffer<DofModel> dofs;
[[vk::binding(6, 0)]] RWStructuredBuffer<uint4> reservations; // first row, rows, first column, columns per row
[[vk::binding(9, 0)]] StructuredBuffer<SpatialMotion> centeredDof;
[[vk::binding(10, 0)]] StructuredBuffer<float4> subtreeCom;
[[vk::binding(11, 0)]] StructuredBuffer<float> qvel;
[[vk::binding(12, 0)]] StructuredBuffer<float> smoothAcceleration;
[[vk::binding(13, 0)]] StructuredBuffer<float> warmstartAcceleration;
[[vk::binding(14, 0)]] RWStructuredBuffer<float> acceleration;
[[vk::binding(15, 0)]] RWStructuredBuffer<float4> searchHistory;
[[vk::binding(18, 0)]] StructuredBuffer<PrescribedMotion> prescribedMotion;
[[vk::binding(19, 0)]] StructuredBuffer<uint> fixedSteps;
[[vk::binding(20, 0)]] RWStructuredBuffer<uint> contactOrder;
[[vk::binding(22, 0)]] StructuredBuffer<uint> contactMergeLevel;
[[vk::binding(25, 0)]] StructuredBuffer<SceneBodyActivity> sceneActivity;
[[vk::binding(40, 0)]] RWStructuredBuffer<Atomic<uint>> contactIslandCounts;
[[vk::binding(41, 0)]] RWStructuredBuffer<uint4> contactIslandDispatch;
[[vk::binding(43, 0)]] RWStructuredBuffer<uint4> contactWorkGrids;
[[vk::binding(45, 0)]] RWStructuredBuffer<uint2> contactRowPrefixes;
[[vk::binding(46, 0)]] RWStructuredBuffer<Atomic<uint>> activeContactCounts;

struct ContactOrderKey
{
    uint4 pairAndSubshapes;
    uint feature;
    uint source;
};

groupshared ContactOrderKey contactKeys[ContactSortTileSize];
groupshared uint activeContacts;
groupshared uint3 sortTile;
groupshared uint workScan[2][ContactWorkGroupSize];
groupshared uint2 contactRowScan[2][ContactRowGroupSize];
groupshared uint reservedTileStart;

// settings[0] holds geometry count and per-world contact, row and column capacities.
// settings[1] holds the body, DOF and world counts and the cone/reference flags.
// The remaining records hold each world's timestep and inverse square root of impratio as float bits.
// topology stores one geom-to-body record per geom, then body records with last DOF of the welded body,
// root body, translational inverse weight as float bits and subtree body count.
uint4 contactBody(uint world, uint geometry)
{
    uint rows, elementBytes;
    topology.GetDimensions(rows, elementBytes);
    const uint count = settings[0].x + settings[1].x;
    const uint base = rows == count ? 0u : world * count;
    return topology[base + settings[0].x + topology[geometry].x];
}

uint nextContactDof(uint first, uint second)
{
    return first == NoIndex ? second : (second == NoIndex ? first : max(first, second));
}

ContactOrderKey readContactKey(uint base, uint source)
{
    const uint index = base + source;
    const uint4 identity = contacts[index].identity;
    return {uint4(contacts[index].geometry.xy, identity.zw), identity.x, source};
}

bool precedesContact(ContactOrderKey a, ContactOrderKey b)
{
    for (uint i = 0; i < 4; ++i)
        if (a.pairAndSubshapes[i] != b.pairAndSubshapes[i])
            return a.pairAndSubshapes[i] < b.pairAndSubshapes[i];
    return a.feature < b.feature || (a.feature == b.feature && a.source < b.source);
}

uint groupContactCount(uint world, uint lane, uint capacity)
{
    __target_switch
    {
    case wgsl:
        if (lane == 0)
            activeContacts = min(contactCount[world].load(), capacity);
        return workgroupUniformLoad(activeContacts);
    default:
        return min(contactCount[world].load(), capacity);
    }
}

void planContactWork(uint3 group, uint lane)
{
    const uint capacity = settings[0].y;
    const uint worlds = settings[1].z;
    const uint phase = group.x;
    const uint rowPhase = settings[2u + worlds].z;
    const uint width = phase == ContactSortWork ? ContactSortTileSize : ContactWorkGroupSize;
    // Tiled reservation shares the device-sorted order for all contact counts.
    const uint minimum = phase == ContactWakeWork || (rowPhase != 0u && (phase == rowPhase || phase == ContactSortWork)) ? 0u :
        (ContactSortTileSize << (phase < ContactMergeWork ? 0u : phase - ContactMergeWork));
    const uint block = (worlds - 1) / ContactWorkGroupSize + 1;
    const uint first = lane * block;
    const uint end = min(first + block, worlds);
    uint size = 0;
    for (uint world = first; world < end; ++world)
    {
        const uint count = min(contactCount[world].load(), capacity);
        size += count > minimum ? (count - 1) / width + 1 : 0;
    }
    workScan[0][lane] = size;
    GroupMemoryBarrierWithGroupSync();
    uint read = 0;
    for (uint stride = 1; stride < ContactWorkGroupSize; stride *= 2)
    {
        const uint previous = lane < stride ? 0 : workScan[read][lane - stride];
        workScan[1 - read][lane] = workScan[read][lane] + previous;
        GroupMemoryBarrierWithGroupSync();
        read = 1 - read;
    }
    const uint base = phase * (worlds + 1);
    uint offset = workScan[read][lane] - size;
    for (uint world = first; world < end; ++world)
    {
        const uint count = min(contactCount[world].load(), capacity);
        offset += count > minimum ? (count - 1) / width + 1 : 0;
        contactWorkOffsets[base + world + 1] = offset;
    }
    if (lane == 0)
    {
        contactWorkOffsets[base] = 0;
        contactWorkGrids[phase] = linearGroupDispatch(workScan[read][ContactWorkGroupSize - 1]);
    }
}

[shader("compute")]
[numthreads(ContactWorkGroupSize, 1, 1)]
void plan_contact_work(uint3 group : SV_GroupID, uint lane : SV_GroupIndex)
{
    planContactWork(group, lane);
}

[shader("compute")]
[numthreads(ContactWorkGroupSize, 1, 1)]
void plan_filtered_contact_work(uint3 group : SV_GroupID, uint lane : SV_GroupIndex)
{
    if (group.x != ContactWakeWork)
        planContactWork(group, lane);
}

void resetIslandWork(uint worlds)
{
    contactIslandCounts[worlds].store(0u);
    contactIslandCounts[worlds + 1u].store(0u);
    contactIslandCounts[worlds + 2u].store(0u);
    contactIslandDispatch[0] = uint4(0u, 1u, 1u, 0u);
    contactIslandDispatch[1] = uint4(0u, 1u, 1u, 0u);
    contactIslandDispatch[2] = uint4(0u, 1u, 1u, 0u);
}

[shader("compute")]
[numthreads(1, 1, 1)]
void reset_contact_island_work()
{
    resetIslandWork(settings[1].z);
}

[shader("compute")]
[numthreads(ContactWorkGroupSize, 1, 1)]
void plan_scene_island_contact_work(uint3 group : SV_GroupID, uint lane : SV_GroupIndex)
{
    if (group.x == 0u && lane == 0u)
        resetIslandWork(settings[1].z);
    planContactWork(group, lane);
}

void resetConstraintRows(uint world, uint worlds)
{
    if (world < worlds)
    {
        rowCounts[2u * world].store(0u);
        rowCounts[2u * world + 1u].store(0u);
    }
}

[shader("compute")]
[numthreads(64, 1, 1)]
void reset_constraint_rows(uint3 id : SV_DispatchThreadID)
{
    resetConstraintRows(linearWorkIndex<64>(id), settings[1].z);
}

[shader("compute")]
[numthreads(64, 1, 1)]
void reset_island_constraint_rows(uint3 id : SV_DispatchThreadID)
{
    const uint world = linearWorkIndex<64>(id);
    const uint worlds = settings[1].z;
    resetConstraintRows(world, worlds);
    if (world == 0u)
        resetIslandWork(worlds);
}

uint3 resolveSortTile(uint3 group, uint capacity)
{
    const uint2 tile = resolveContactTile(group, ContactSortWork, settings[1].z, ContactSortTileSize);
    const uint count = tile.x == NoIndex ? 0 : min(contactCount[tile.x].load(), capacity);
    return uint3(tile, count);
}

void sortContactTile<let PreFiltered : bool>(uint base, uint planeOffset, uint first, uint size, uint lane)
{
    uint length = 1u;
    while (length < size)
        length *= 2;
    const ContactOrderKey empty = {uint4(NoIndex), NoIndex, NoIndex};
    for (uint i = lane; i < length; i += ContactWorkGroupSize)
    {
        const uint src = i < size ? (PreFiltered ? contactOrder[base + planeOffset + first + i] : (first + i)) : 0u;
        contactKeys[i] = i < size ? readContactKey(base, src) : empty;
    }
    GroupMemoryBarrierWithGroupSync();
    for (uint span = 2; span <= length; span *= 2)
    {
        for (uint stride = span / 2; stride > 0; stride /= 2)
        {
            for (uint pair = lane; pair < length / 2u; pair += ContactWorkGroupSize)
            {
                const uint left = 2u * pair - (pair & (stride - 1u));
                const uint right = left + stride;
                const ContactOrderKey a = contactKeys[left], b = contactKeys[right];
                if (precedesContact(a, b) != ((left & span) == 0))
                {
                    contactKeys[left] = b;
                    contactKeys[right] = a;
                }
            }
            GroupMemoryBarrierWithGroupSync();
        }
    }
}

void runSortContactTiles<let PreFiltered : bool>(uint3 group, uint lane)
{
    const uint capacity = settings[0].y;
    const uint worlds = settings[1].z;
    uint3 tile;
    __target_switch
    {
    case wgsl:
        if (lane == 0)
            sortTile = resolveSortTile(group, capacity);
        tile = workgroupUniformLoad(sortTile);
        break;
    default:
        tile = resolveSortTile(group, capacity);
        break;
    }
    if (tile.z == 0)
        return;
    const uint first = tile.y;
    const uint size = min(tile.z - first, ContactSortTileSize);
    const uint base = tile.x * capacity;
    sortContactTile<PreFiltered>(base, worlds * capacity, first, size, lane);
    for (uint i = lane; i < size; i += ContactWorkGroupSize)
        contactOrder[base + first + i] = contactKeys[i].source;
}

[shader("compute")]
[numthreads(ContactWorkGroupSize, 1, 1)]
void sort_contact_tiles(uint3 group : SV_GroupID, uint lane : SV_GroupIndex)
{
    runSortContactTiles<false>(group, lane);
}

[shader("compute")]
[numthreads(ContactWorkGroupSize, 1, 1)]
void sort_filtered_contact_tiles(uint3 group : SV_GroupID, uint lane : SV_GroupIndex)
{
    runSortContactTiles<true>(group, lane);
}

[shader("compute")]
[numthreads(ContactWorkGroupSize, 1, 1)]
void merge_contact_tiles(uint3 group : SV_GroupID, uint lane : SV_GroupIndex)
{
    const uint capacity = settings[0].y;
    const uint worlds = settings[1].z;
    const uint level = contactMergeLevel[0];
    const uint2 tile = resolveContactTile(group, ContactMergeWork + level, worlds, ContactWorkGroupSize);
    if (tile.x == NoIndex)
        return;
    const uint index = tile.y + lane;
    const uint count = min(contactCount[tile.x].load(), capacity);
    if (index >= count)
        return;
    const uint base = tile.x * capacity;
    const uint plane = worlds * capacity;
    const uint input = base + (level & 1u) * plane;
    const uint output = base + ((level + 1) & 1u) * plane;
    const uint width = ContactSortTileSize << level;
    const uint start = index / (2 * width) * (2 * width);
    const uint mid = min(start + width, count);
    const uint end = min(mid + width, count);
    const bool left = index < mid;
    const uint other = left ? mid : start;
    uint lo = other;
    uint hi = left ? end : mid;
    const uint source = contactOrder[input + index];
    const ContactOrderKey key = readContactKey(base, source);
    while (lo < hi)
    {
        const uint split = (lo + hi) / 2;
        if (precedesContact(readContactKey(base, contactOrder[input + split]), key))
            lo = split + 1;
        else
            hi = split;
    }
    const uint rank = index - (left ? start : mid) + lo - other;
    contactOrder[output + start + rank] = source;
}

uint contactColumnCount(uint a, uint b)
{
    uint width = 0;
    while (a != b)
    {
        const uint next = nextContactDof(a, b);
        if (next == a)
            a = dofs[a].indices.y;
        else
            b = dofs[b].indices.y;
        ++width;
    }
    return width;
}

uint2 measureContactRows<let Controlled : bool>(uint world, Contact contact, bool elliptic)
{
    const float skin = Controlled ? 1.0e-4f : 0.0;
    const bool separated = contact.positionDistance.w - contact.normalMargin.w > skin;
    if ((contact.geometry.w & ContactConstraint) == 0 || (separated && contact.tangentAdhesion.w == 0.0))
        return uint2(0u);
    const uint a = contactBody(world, contact.geometry.x).x;
    const uint b = contactBody(world, contact.geometry.y).x;
    if (Controlled)
    {
        const uint bodyBase = world * settings[1].x;
        const bool awakeA = a != NoIndex && sceneActivity[bodyBase + topology[contact.geometry.x].x].group == NoIndex;
        const bool awakeB = b != NoIndex && sceneActivity[bodyBase + topology[contact.geometry.y].x].group == NoIndex;
        if (!awakeA && !awakeB)
            return uint2(0u);
    }
    const uint height = contactConstraintRows(contact, elliptic);
    return uint2(height, height == 0u ? 0u : contactColumnCount(a, b));
}

uint2 scanContactRows(uint lane, uint2 inclusive, out uint2 total)
{
    uint bank = 0u;
    contactRowScan[bank][lane] = inclusive;
    GroupMemoryBarrierWithGroupSync();
    [ForceUnroll]
    for (uint stride = 1u; stride < ContactRowGroupSize; stride *= 2u)
    {
        if (lane >= stride)
            inclusive += contactRowScan[bank][lane - stride];
        bank ^= 1u;
        contactRowScan[bank][lane] = inclusive;
        GroupMemoryBarrierWithGroupSync();
    }
    total = contactRowScan[bank][ContactRowGroupSize - 1u];
    return inclusive;
}

void emitContactRows<let Prescribed : bool>(uint worldIndex, uint i, uint4 span, Contact contact);

void reserveContactRows<let Controlled : bool, let SingleTile : bool, let EmitLocal : bool>(uint3 group, uint lane)
{
    const uint4 limits = settings[0];
    const bool elliptic = (settings[1].w & EllipticCone) != 0;
    const uint world = group.y;
    const uint count = groupContactCount(world, lane, limits.y);
    const uint base = world * limits.y;
    const bool localOrder = SingleTile || count <= ContactSortTileSize;
    const bool emitLocal = EmitLocal && localOrder;
    if (localOrder && count > 1u)
        sortContactTile<false>(base, 0u, 0u, count, lane);
    uint merges = 0;
    if (!SingleTile)
        for (uint width = ContactSortTileSize; width < count; width *= 2)
            ++merges;
    const uint order = base + (merges & 1u) * settings[1].z * limits.y;
    uint2 totals = uint2(0u);
    for (uint first = 0; first < count; first += ContactRowGroupSize)
    {
        const bool live = first + lane < count;
        uint index = 0u;
        uint2 shape = uint2(0u);
        Contact contact;
        if (live)
        {
            const uint position = first + lane;
            if (localOrder)
                index = base + (count == 1u ? 0u : contactKeys[position].source);
            else if (!SingleTile)
                index = base + contactOrder[order + position];
            contact = contacts[index];
            shape = measureContactRows<Controlled>(world, contact, elliptic);
        }
        const uint2 size = uint2(shape.x, shape.x * shape.y);
        uint2 tileTotal;
        const uint2 finish = totals + scanContactRows(lane, size, tileTotal);
        totals += tileTotal;
        GroupMemoryBarrierWithGroupSync();
        if (live)
        {
            const bool accepted = shape.x != 0 && all(finish <= limits.zw);
            const uint2 block = finish - size;
            const uint4 span = accepted ? uint4(block.x, shape.x, block.y, shape.y) : uint4(0u);
            reservations[index] = span;
            if (emitLocal && accepted)
                emitContactRows<true>(world, index - base, span, contact);
        }
    }
    if (EmitLocal && SingleTile)
    {
        if (lane == 0)
        {
            rowCounts[2 * world].store(totals.x);
            rowCounts[2 * world + 1].store(totals.y);
        }
        return;
    }
    const uint tiles = count / ContactRowGroupSize + uint(count % ContactRowGroupSize != 0);
    if (lane == 0)
    {
        rowCounts[2 * world].store(totals.x);
        rowCounts[2 * world + 1].store(totals.y);
        reservedTileStart = NoIndex;
        if (!emitLocal && totals.x != 0)
        {
            const uint firstTile = contactRowTileCount[0].add(tiles);
            const uint4 grid = linearGroupDispatch(firstTile + tiles);
            contactRowGrid[0].max(grid.x);
            contactRowGrid[1].max(grid.y);
            reservedTileStart = firstTile;
        }
    }
    GroupMemoryBarrierWithGroupSync();
    if (reservedTileStart != NoIndex)
        for (uint tile = lane; tile < tiles; tile += ContactRowGroupSize)
            contactRowTiles[reservedTileStart + tile] = base + tile * ContactRowGroupSize;
}

[shader("compute")]
[numthreads(ContactRowGroupSize, 1, 1)]
void reserve_contact_rows(uint3 group : SV_GroupID, uint lane : SV_GroupIndex)
{
    reserveContactRows<false, false, false>(group, lane);
}

[shader("compute")]
[numthreads(ContactRowGroupSize, 1, 1)]
void reserve_scene_contact_rows(uint3 group : SV_GroupID, uint lane : SV_GroupIndex)
{
    reserveContactRows<true, false, false>(solverDispatchId(group), lane);
}

[shader("compute")]
[numthreads(ContactRowGroupSize, 1, 1)]
void reserve_compact_scene_contact_rows(uint3 group : SV_GroupID, uint lane : SV_GroupIndex)
{
    reserveContactRows<true, true, false>(solverDispatchId(group), lane);
}

[shader("compute")]
[numthreads(ContactRowGroupSize, 1, 1)]
void make_scene_contact_rows(uint3 group : SV_GroupID, uint lane : SV_GroupIndex)
{
    reserveContactRows<true, false, true>(solverDispatchId(group), lane);
}

[shader("compute")]
[numthreads(ContactRowGroupSize, 1, 1)]
void make_compact_scene_contact_rows(uint3 group : SV_GroupID, uint lane : SV_GroupIndex)
{
    reserveContactRows<true, true, true>(solverDispatchId(group), lane);
}

uint contactRowPhase(uint worlds)
{
    return settings[2u + worlds].z;
}

[shader("compute")]
[numthreads(64, 1, 1)]
void reset_active_contact_counts(uint3 id : SV_DispatchThreadID)
{
    const uint world = linearWorkIndex<64>(id);
    if (world < settings[1].z)
        activeContactCounts[world].store(0u);
}

[shader("compute")]
[numthreads(ContactWorkGroupSize, 1, 1)]
void filter_active_scene_contacts(uint3 group : SV_GroupID, uint lane : SV_GroupIndex)
{
    const uint worlds = settings[1].z;
    const uint capacity = settings[0].y;
    const uint2 tile = resolveContactTile(group, ContactWakeWork, worlds, ContactWorkGroupSize);
    if (tile.x == NoIndex)
        return;
    const uint count = min(contactCount[tile.x].load(), capacity);
    const uint pos = tile.y + lane;
    if (pos >= count)
        return;
    const uint base = tile.x * capacity;
    const uint index = base + pos;
    reservations[index] = uint4(0u);
    const bool elliptic = (settings[1].w & EllipticCone) != 0u;
    if (measureContactRows<true>(tile.x, contacts[index], elliptic).x != 0u)
    {
        const uint slot = activeContactCounts[tile.x].add(1u);
        contactOrder[base + worlds * capacity + slot] = pos;
    }
}

uint sortedContactIndex(uint world, uint position, uint count, uint capacity, uint worlds)
{
    const uint base = world * capacity;
    const uint merges = count <= ContactSortTileSize ? 0u :
        uint(firstbithigh(count - 1u) - firstbithigh(ContactSortTileSize - 1u));
    return base + contactOrder[base + (merges & 1u) * worlds * capacity + position];
}

void measureContactTile<let Controlled : bool>(uint3 group, uint lane)
{
    const uint worlds = settings[1].z;
    const uint capacity = settings[0].y;
    const uint phase = contactRowPhase(worlds);
    // Resolve once for the entire dispatch tile, including on WGSL.
    if (lane == 0u)
    {
        const uint2 tile = resolveContactTile(group, phase, worlds, ContactRowGroupSize);
        sortTile = uint3(tile, tile.x == NoIndex ? 0u : min(contactCount[tile.x].load(), capacity));
    }
    uint3 tile;
    __target_switch
    {
    case wgsl: tile = workgroupUniformLoad(sortTile); break;
    default:
        GroupMemoryBarrierWithGroupSync();
        tile = sortTile;
        break;
    }
    const uint position = tile.y + lane;
    const bool live = position < tile.z;
    const uint index = live ? sortedContactIndex(tile.x, position, tile.z, capacity, worlds) : 0u;
    const uint2 shape = live ? measureContactRows<Controlled>(tile.x, contacts[index],
        (settings[1].w & EllipticCone) != 0u) : uint2(0u);
    const uint2 size = uint2(shape.x, shape.x * shape.y);
    uint2 total;
    const uint2 offset = scanContactRows(lane, size, total) - size;
    if (live)
        reservations[index] = uint4(offset.x, shape.x, offset.y, shape.y);
    if (lane == 0u && tile.z != 0u)
        contactRowPrefixes[linearWorkIndex<1>(group)] = total;
}

[shader("compute")]
[numthreads(ContactRowGroupSize, 1, 1)]
void measure_contact_tiles(uint3 group : SV_GroupID, uint lane : SV_GroupIndex)
{
    measureContactTile<false>(group, lane);
}

[shader("compute")]
[numthreads(ContactRowGroupSize, 1, 1)]
void measure_scene_contact_tiles(uint3 group : SV_GroupID, uint lane : SV_GroupIndex)
{
    measureContactTile<true>(group, lane);
}

[shader("compute")]
[numthreads(ContactRowGroupSize, 1, 1)]
void scan_contact_tiles(uint3 group : SV_GroupID, uint lane : SV_GroupIndex)
{
    const uint world = group.y;
    const uint worlds = settings[1].z;
    const uint base = contactRowPhase(worlds) * (worlds + 1u);
    const uint begin = contactWorkOffsets[base + world];
    const uint end = contactWorkOffsets[base + world + 1u];
    const uint tilesPerLane = (end - begin + ContactRowGroupSize - 1u) / ContactRowGroupSize;
    const uint first = begin + lane * tilesPerLane;
    const uint last = min(first + tilesPerLane, end);
    uint2 sum = uint2(0u);
    for (uint tile = first; tile < last; ++tile)
        sum += contactRowPrefixes[tile];
    uint2 total;
    uint2 offset = scanContactRows(lane, sum, total) - sum;
    for (uint tile = first; tile < last; ++tile)
    {
        const uint2 size = contactRowPrefixes[tile];
        contactRowPrefixes[tile] = offset;
        offset += size;
    }
    if (lane == 0u)
    {
        rowCounts[2u * world].store(total.x);
        rowCounts[2u * world + 1u].store(total.y);
    }
}

float3 contactDirection(Contact contact, uint axis)
{
    switch (axis)
    {
    case 0: return contact.normalMargin.xyz;
    case 1: return contact.tangentAdhesion.xyz;
    default: return contact.bitangent.xyz;
    }
}

float jacobianValue(Contact contact, uint axis, float3 pointVelocity, float3 angularVelocity)
{
    return axis < 3 ? dot(contactDirection(contact, axis), pointVelocity) :
                      dot(contactDirection(contact, axis - 3), angularVelocity);
}

float contactRowVelocity(Contact contact, uint row, uint count, bool elliptic, float3 linear, float3 angular)
{
    if (elliptic)
        return jacobianValue(contact, row, linear, angular);
    float value = dot(contact.normalMargin.xyz, linear);
    if (count > 1)
    {
        const uint axis = row / 2 + 1;
        const float direction = (row & 1u) == 0 ? 1.0 : -1.0;
        value += direction * contactFriction(contact, axis - 1) * jacobianValue(contact, axis, linear, angular);
    }
    return value;
}

SpatialMotion contactPrescribedMotion(uint geometry, uint world, uint step, float3 point)
{
    const uint row = topology[geometry].y;
    if (row != NoIndex)
    {
        uint rows, stride, worlds;
        prescribedMotion.GetDimensions(rows, stride);
        contactCount.GetDimensions(worlds, stride);
        const PrescribedMotion motion = prescribedMotion[world * (rows / worlds) + row];
        if (motion.step == step)
            return spatial(motion.angular.xyz, motion.linear.xyz + cross(motion.angular.xyz, point - motion.center));
    }
    return spatial(float3(0.0), float3(0.0));
}

void emitContactRows<let Prescribed : bool>(uint worldIndex, uint i, uint4 span, Contact contact)
{
    const uint4 limits = settings[0];
    const uint4 config = settings[1];
    const float2 world = asfloat(settings[2 + worldIndex].xy);
    const bool elliptic = (config.w & EllipticCone) != 0;
    const bool implicitContact = (config.w & (DiscreteConstraints | ImplicitContactStabilization)) != 0;
    const bool unclamped = implicitContact || (config.w & UnclampedReference) != 0;
    const uint4 bodyA = contactBody(worldIndex, contact.geometry.x);
    const uint4 bodyB = contactBody(worldIndex, contact.geometry.y);
    float weight = asfloat(bodyA.z) + asfloat(bodyB.z);
    const float ratio = world.y * world.y;
    const float friction = contact.friction.x;
    if (!elliptic && span.y > 1)
        weight = (weight + friction * friction * weight) * 2.0 * friction * friction * ratio;

    const float position = contact.positionDistance.w - contact.normalMargin.w;
    const bool subStepRigidRef = implicitContact && contact.reference.x > 0.0 && contact.reference.x < world.x;
    const bool staticBoundary = subStepRigidRef && (bodyA.x == NoIndex || bodyB.x == NoIndex);
    const float4 effectiveImpedance = staticBoundary
                                          ? float4(max(contact.impedance.x, 0.97), max(contact.impedance.y, 0.998),
                                                   contact.impedance.z, contact.impedance.w)
                                          : contact.impedance;
    const float3 kbi = impedanceParameters(contact.reference.xy, effectiveImpedance, contact.extra.x, position,
                                           world.x, unclamped);
    const uint contactFlags = implicitContact ? (config.w | DiscreteConstraints) : config.w;
    const float4 response = constraintResponse(ContactRow, kbi, weight, world.x, contactFlags, contact.reference.x);
    const float2 frictionReference = any(contact.reference.zw != float2(0.0)) ?
                                        contact.reference.zw : contact.reference.xy;
    const float tangentialDamping = impedanceParameters(frictionReference, effectiveImpedance, contact.extra.x,
                                                        position, world.x, unclamped).y;
    const float tangentialFactor = implicitContact ? 1.0 + world.x * tangentialDamping : 1.0;
    const uint base = worldIndex * limits.w + span.z;
    const uint dofBase = worldIndex * config.y;
    float3 prescribedLinear = float3(0.0);
    float3 prescribedAngular = float3(0.0);
    if (Prescribed)
    {
        const uint step = fixedSteps[worldIndex] + 1u;
        const float3 point = contact.positionDistance.xyz;
        const SpatialMotion a = contactPrescribedMotion(contact.geometry.x, worldIndex, step, point);
        const SpatialMotion b = contactPrescribedMotion(contact.geometry.y, worldIndex, step, point);
        prescribedLinear = b.linear.xyz - a.linear.xyz;
        prescribedAngular = b.angular.xyz - a.angular.xyz;
    }
    precise float velocities[MaxContactRows];
    for (uint row = 0; row < span.y; ++row)
        velocities[row] = Prescribed ? contactRowVelocity(contact, row, span.y, elliptic, prescribedLinear,
                                                           prescribedAngular) : 0.0;
    const uint bodyBase = worldIndex * config.x;
    const float3 offsetA = contact.positionDistance.xyz - subtreeCom[bodyBase + bodyA.y].xyz;
    const float3 offsetB = contact.positionDistance.xyz - subtreeCom[bodyBase + bodyB.y].xyz;
    uint firstDof = bodyA.x;
    uint secondDof = bodyB.x;
    for (uint j = 0; j < span.w; ++j)
    {
        const uint dof = nextContactDof(firstDof, secondDof);
        const bool negative = dof == firstDof;
        const SpatialMotion coordinate = centeredDof[dofBase + dof];
        const float sign = negative ? -1.0 : 1.0;
        const float3 angular = sign * coordinate.angular.xyz;
        const float3 linear = sign * coordinate.linear.xyz + cross(angular, negative ? offsetA : offsetB);
        const float speed = qvel[dofBase + dof];
        for (uint row = 0; row < span.y; ++row)
        {
            const float value = contactRowVelocity(contact, row, span.y, elliptic, linear, angular);
            columns[base + row * span.w + j] = {dof, value};
            velocities[row] += value * speed;
        }
        if (negative)
            firstDof = dofs[dof].indices.y;
        else
            secondDof = dofs[dof].indices.y;
    }

    const bool coulomb = (config.w & CoulombFriction) != 0u;
    const float tangentSlip = (elliptic && span.y > 1)
                                  ? length(float2(velocities[1], span.y > 2 ? velocities[2] : 0.0))
                                  : 0.0;
    const float motionSpeed = max(abs(velocities[0]), tangentSlip);
    const float deepOverlap = saturate((-position - 0.025) * 25.0);
    const float slideAtten = saturate((motionSpeed - 0.04) * 6.25) * (1.0 - deepOverlap);
    const float depenRate = lerp(min(0.20 / world.x, 10.0), 0.35, slideAtten);
    const float maxRecovery = asfloat(settings[2u + config.z].w);
    const float maxDepenVel = asfloat(settings[3u + config.z].x);
    const float slop = min(0.001, 0.25 * maxRecovery);
    const float excessPos = clamp(position + slop, -maxRecovery, 0.0);
    const float clampedPos = clamp(position, -maxRecovery, 0.0);
    for (uint row = 0; row < span.y; ++row)
    {
        const float velocity = velocities[row];
        float d = response.x;
        // Deep overlap (spawned bodies, tunnelling impacts) recovers at a bounded rate. The
        // impedance above still sees the true depth; only the spring target is limited.
        // Resting scene contacts use 1 mm slop and 0.20/dt Baumgarte; shallow fast-sliding
        // contacts attenuate depenetration rate, while genuine >2.5 cm overlaps keep full recovery.
        const float depenVel = subStepRigidRef
                                   ? min(-depenRate * excessPos, maxDepenVel)
                                   : min(-response.y * clampedPos * world.x / response.w, maxDepenVel);
        const float posAccel = depenVel / world.x;
        float acceleration = posAccel - (response.z * velocity) / response.w;
        if (((velocity < -0.05 && -velocity * world.x >= -position) ||
             (tangentSlip > 0.08 && velocity < 0.0 && -position < 0.025)) &&
            contact.extra.z == 0.0)
            acceleration = min(acceleration, -velocity / world.x);
        float frictionCoefficient = 0.0;
        if (elliptic && row > 0)
        {
            const float mu = contactFriction(contact, row - 1);
            const float scale = row == 1 ? ratio : ratio * friction * friction / (mu * mu);
            d /= scale;
            if (coulomb)
            {
                // Coulomb rows aim to arrest slip within this step while staying bounded by mu * normalForce.
                frictionCoefficient = mu;
                acceleration = -velocity / world.x;
            }
            else
            {
                acceleration = -tangentialDamping * velocity / tangentialFactor;
            }
        }
        else if (elliptic && contact.extra.z > 0.0 && velocity < -contact.extra.w)
        {
            // Restitution targets a separating velocity. The incoming speed
            // is sampled before applying this step's accelerations.
            d = constraintDiagonal(weight, MaxImpedance);
            acceleration = -(1.0 + contact.extra.z) * velocity / world.x;
        }
        else if (contact.tangentAdhesion.w != 0.0)
            acceleration += contact.tangentAdhesion.w / (d * (elliptic ? 1 : span.y));

        ConstraintRow result;
        result.layout = uint4(span.z + row * span.w, span.w, i, row);
        result.state = float4(elliptic && row > 0 ? contact.normalMargin.w : contact.positionDistance.w,
                              contact.normalMargin.w, velocity, acceleration);
        result.diagonal = d;
        result.frictionLoss = frictionCoefficient;
        result.kind = coulomb && row > 0 ? ContactFrictionRow : ContactRow;
        rows[worldIndex * limits.z + span.x + row] = result;
    }
}

void buildContactRows<let Prescribed : bool>(uint3 group, uint lane)
{
    const uint tile = linearWorkIndex<1>(group);
    if (tile >= contactRowTileCount[0].load())
        return;
    const uint limit = settings[0].y;
    const uint first = contactRowTiles[tile];
    const uint world = first / limit;
    const uint i = first % limit + lane;
    if (i >= min(contactCount[world].load(), limit))
        return;
    const uint index = first + lane;
    const uint4 span = reservations[index];
    if (span.y != 0)
        emitContactRows<Prescribed>(world, i, span, contacts[index]);
}

[shader("compute")]
[numthreads(ContactRowGroupSize, 1, 1)]
void build_contact_rows(uint3 group : SV_GroupID, uint lane : SV_GroupIndex)
{
    buildContactRows<false>(group, lane);
}

[shader("compute")]
[numthreads(ContactRowGroupSize, 1, 1)]
void build_controlled_contact_rows(uint3 group : SV_GroupID, uint lane : SV_GroupIndex)
{
    buildContactRows<true>(group, lane);
}

void buildTiledContactRows<let Prescribed : bool>(uint3 group, uint lane)
{
    const uint worlds = settings[1].z;
    const uint4 limits = settings[0];
    const uint2 tile = resolveContactTile(group, contactRowPhase(worlds), worlds, ContactRowGroupSize);
    if (tile.x == NoIndex)
        return;
    const uint count = min(contactCount[tile.x].load(), limits.y);
    const uint position = tile.y + lane;
    if (position >= count)
        return;
    const uint index = sortedContactIndex(tile.x, position, count, limits.y, worlds);
    uint4 span = reservations[index];
    span.xz += contactRowPrefixes[linearWorkIndex<1>(group)];
    if (span.y == 0u || any(span.xz + uint2(span.y, span.y * span.w) > limits.zw))
    {
        reservations[index] = uint4(0u);
        return;
    }
    reservations[index] = span;
    emitContactRows<Prescribed>(tile.x, index - tile.x * limits.y, span, contacts[index]);
}

[shader("compute")]
[numthreads(ContactRowGroupSize, 1, 1)]
void build_tiled_contact_rows(uint3 group : SV_GroupID, uint lane : SV_GroupIndex)
{
    buildTiledContactRows<false>(group, lane);
}

[shader("compute")]
[numthreads(ContactRowGroupSize, 1, 1)]
void build_tiled_controlled_contact_rows(uint3 group : SV_GroupID, uint lane : SV_GroupIndex)
{
    buildTiledContactRows<true>(group, lane);
}

uint activeConstraintRows(uint world, uint4 limits)
{
    const uint rowCount = rowCounts[2 * world].load();
    const uint columnCount = rowCounts[2 * world + 1].load();
    // Keep the overflow in the counters and skip any incomplete matrix.
    return rowCount <= limits.z && columnCount <= limits.w ? rowCount : NoIndex;
}

void seedContactAcceleration<let ResetTranspose : bool, let SceneActivity : bool>(uint3 id)
{
    id = solverDispatchId(id);
    const uint4 config = settings[1];
    if (id.x >= config.y || id.y == NoIndex)
        return;
    const uint nv = config.y;
    if (ResetTranspose)
        transposeAddress[transposeCursorBase(id.y, nv) + id.x].store(0u);
    const uint count = activeConstraintRows(id.y, settings[0]);
    if (count == NoIndex)
        return;
    const uint index = id.y * config.y + id.x;
    const bool warmstart = (config.w & DisableWarmstart) == 0 && count != 0u;
    acceleration[index] = warmstart ? warmstartAcceleration[index] : smoothAcceleration[index];
    if (SceneActivity && count != 0u)
    {
        const uint body = id.y * config.x + dofs[id.x].indices.x;
        // The local solver consumes the activity bit before writing search history.
        searchHistory[index].w = sceneActivity[body].group == NoIndex ? 1.0 : 0.0;
    }
}

[shader("compute")]
[numthreads(64, 1, 1)]
void seed_contact_acceleration(uint3 id : SV_DispatchThreadID)
{
    seedContactAcceleration<true, false>(id);
}

[shader("compute")]
[numthreads(64, 1, 1)]
void seed_local_contact_acceleration(uint3 id : SV_DispatchThreadID)
{
    seedContactAcceleration<false, false>(id);
}

[shader("compute")]
[numthreads(64, 1, 1)]
void seed_scene_local_contact_acceleration(uint3 id : SV_DispatchThreadID)
{
    seedContactAcceleration<false, true>(id);
}
