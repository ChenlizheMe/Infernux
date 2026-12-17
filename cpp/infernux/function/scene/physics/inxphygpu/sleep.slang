// SPDX-FileCopyrightText: 2025 The Newton Developers
// SPDX-FileCopyrightText: 2026 Infernux contributors
// SPDX-License-Identifier: Apache-2.0
// Adapted from MuJoCo Warp _src/island.py and _src/sleep.py.

#include "model.slang"
#include "fixed_world_selection.slang"
#include "contact.slang"
#include "constraint_data.slang"
#include "contact_work.slang"
#include "prescribed_motion.slang"
#include "scene_motion.slang"
#include "tree_activity.slang"
#include "solver_worlds.slang"
#include "scene_joint_state.slang"

[[vk::binding(2, 0)]] RWStructuredBuffer<TreeActivity> activity;
[[vk::binding(3, 0)]] RWStructuredBuffer<float> qvel;
[[vk::binding(4, 0)]] RWStructuredBuffer<float> qacc;
[[vk::binding(5, 0)]] StructuredBuffer<float> appliedForce;
[[vk::binding(9, 0)]] StructuredBuffer<Contact> contacts;
[[vk::binding(10, 0)]] RWStructuredBuffer<Atomic<uint>> contactCounts;
[[vk::binding(11, 0)]] StructuredBuffer<uint4> constraintSettings;
[[vk::binding(12, 0)]] StructuredBuffer<uint4> colliderTopology;
[[vk::binding(22, 0)]] RWStructuredBuffer<float> previousAcceleration;
[[vk::binding(27, 0)]] StructuredBuffer<ModelDimensions> sceneDimensions;
[[vk::binding(28, 0)]] StructuredBuffer<BodyModel> sceneBodies;
[[vk::binding(29, 0)]] StructuredBuffer<uint> sceneFixedSteps;
[[vk::binding(30, 0)]] StructuredBuffer<PrescribedMotion> scenePrescribed;
[[vk::binding(31, 0)]] StructuredBuffer<uint4> sceneJointModels;
[[vk::binding(33, 0)]] StructuredBuffer<uint> sceneStepStatus;
[[vk::binding(34, 0)]] RWStructuredBuffer<SceneBodyActivity> sceneActivity;
[[vk::binding(35, 0)]] StructuredBuffer<float4> sceneSleepSettings; // Quiet time, point speed, numerical substeps.
[[vk::binding(36, 0)]] StructuredBuffer<float> sceneCommandedForce;
[[vk::binding(37, 0)]] StructuredBuffer<float> sceneTimestep;
[[vk::binding(38, 0)]] StructuredBuffer<float> scenePositions;
[[vk::binding(39, 0)]] StructuredBuffer<JointModel> sceneFreeJoints;
[[vk::binding(40, 0)]] RWStructuredBuffer<float> sceneSmoothForce;
[[vk::binding(41, 0)]] RWStructuredBuffer<SceneSleepSpheres> sceneSleepSpheres;
[[vk::binding(42, 0)]] StructuredBuffer<float4> sceneGravity;

uint parentOf<let Wake : bool>(uint base, uint tree)
{
    if (Wake)
        return activity[base + tree].wakeParent.load();
    return activity[base + tree].islandParent.load();
}

uint rootOf<let Wake : bool>(uint base, uint tree)
{
    uint parent = parentOf<Wake>(base, tree);
    while (parent != tree)
    {
        const uint ancestor = parentOf<Wake>(base, parent);
        if (ancestor < parent)
        {
            if (Wake)
                activity[base + tree].wakeParent.min(ancestor);
            else
                activity[base + tree].islandParent.min(ancestor);
        }
        tree = parent;
        parent = ancestor;
    }
    return tree;
}

void linkTrees<let Wake : bool>(uint base, uint left, uint right)
{
    while (true)
    {
        const uint a = rootOf<Wake>(base, left);
        const uint b = rootOf<Wake>(base, right);
        if (a == b)
            return;
        const uint low = min(a, b);
        const uint high = max(a, b);
        uint observed;
        if (Wake)
            observed = activity[base + high].wakeParent.compareExchange(high, low);
        else
            observed = activity[base + high].islandParent.compareExchange(high, low);
        if (observed == high)
            return;
    }
}

// Scene bodies are independent free trees. Their active contact and joint
// edges use device union/find for connected sleep/wake islands.
void beginSceneWake(uint3 id, ModelDimensions size)
{
    const uint index = id.y * size.state.z + id.x;
    const uint2 dofs = sceneBodies[id.x].dofs.xy;
    SceneBodyActivity state = sceneActivity[index];
    bool forced = state.jointEdited != 0u;
    if (state.jointEdited != 0u)
    {
        state.marker = 0u;
        state.jointEdited = 0u;
        sceneActivity[index] = state;
    }
    for (uint dof = 0; dof < dofs.y && !forced; ++dof)
        forced = appliedForce[id.y * size.state.y + dofs.x + dof] != 0.0;
    const bool awake = dofs.y != 0 && (state.group == NoIndex || forced);
    // Joint islands retain their group root across sleep; contact sleepers link via live touching edges.
    activity[index].wakeParent.store(awake ? id.x : min(id.x, state.group));
    activity[index].islandParent.store(id.x);
    activity[index].wakeAge.store(!awake ? NoIndex : (forced || state.marker == 0u ? 0u : 2u));
    activity[index].quietAge.store(0u); // Low 16 bits: stationary supports; high 16 bits: coupled dynamic/joint/moving touches.
    activity[index].proximityPeer.store(0u);
    activity[index].deferredSleeper.store(NoIndex);
}

[shader("compute")]
[numthreads(64, 1, 1)]
void begin_scene_wakes(uint3 id : SV_DispatchThreadID)
{
    id = solverDispatchId(id);
    const ModelDimensions size = sceneDimensions[0];
    if (id.x < size.state.z && fixedDispatchWorldEnabled(id.y))
        beginSceneWake(id, size);
}

bool sceneSupportMoves(uint world, uint body, ModelDimensions size)
{
    const uint step = sceneFixedSteps[world] + 1u;
    if (sceneActivity[world * size.state.z + body].marker == step)
        return true;
    const uint row = prescribedRow(sceneBodies[body], size.layout.y);
    if (row == NoIndex)
        return false;
    const PrescribedMotion motion = scenePrescribed[world * prescribedStride(size, sceneBodies[0]) + row];
    return motion.step == step && (any(motion.linear.xyz != 0.0) || any(motion.angular.xyz != 0.0));
}

void recordProximityPeer(uint index, uint peer)
{
    const uint encoded = peer + 1u;
    const uint previous = activity[index].proximityPeer.compareExchange(0u, encoded);
    if (previous != 0u && previous != encoded)
        activity[index].proximityPeer.store(NoIndex);
}

float proximityClosingTravel(uint worldDofs, BodyModel body, float3 direction, float h, float gap)
{
    if (body.hierarchy.x != 0u || body.hierarchy.z != 1u || body.dofs.y != 6u ||
        body.subtree.y != 1u || body.subtree.w != 0u)
        return gap;
    const uint dof = worldDofs + body.dofs.x;
    const float3 velocity = float3(qvel[dof], qvel[dof + 1u], qvel[dof + 2u]);
    const float3 acceleration = float3(qacc[dof], qacc[dof + 1u], qacc[dof + 2u]);
    const float3 spin = float3(qvel[dof + 3u], qvel[dof + 4u], qvel[dof + 5u]);
    const float3 spinAccel = float3(qacc[dof + 3u], qacc[dof + 4u], qacc[dof + 5u]);
    const float lever = length(body.inertialPosition.xyz) + length(body.sleepExtents.xyz);
    const float vClose = max(0.0, dot(velocity, direction)) + length(spin) * lever;
    const float aClose = max(0.0, dot(acceleration, direction)) + (length(spinAccel) + dot(spin, spin)) * lever;
    // Bound velocity and acceleration separately because warm starting can oppose the acceleration term.
    return h * (vClose + h * aClose);
}

// 0: energetic impact/command (wakes full connected sleeping island),
// 1: moderate local motion (wakes direct touching sleeper),
// 2: quiet boundary body (keeps adjacent sleepers at rest).
uint awakeContactWakeTier(uint world, uint base, uint awakeBody, ModelDimensions size, bool supportsSleeperFromBelow)
{
    if (activity[base + awakeBody].wakeAge.load() == 0u)
        return 0u;
    const BodyModel body = worldBody(sceneBodies, world, awakeBody);
    if (body.hierarchy.x != 0u || body.hierarchy.z != 1u || body.dofs.y != 6u || body.subtree.y != 1u)
        return 0u;
    const uint dof = world * size.state.y + body.dofs.x;
    const float3 velocity = float3(qvel[dof], qvel[dof + 1u], qvel[dof + 2u]);
    const float3 spin = float3(qvel[dof + 3u], qvel[dof + 4u], qvel[dof + 5u]);
    const float lever = length(body.inertialPosition.xyz) + length(body.sleepExtents.xyz);
    const float pointSpeed = length(velocity) + length(spin) * lever;
    const uint worlds = constraintSettings[1].z;
    const float sleepPointSpeed = 2.0 * asfloat(constraintSettings[worlds + 4u].z);
    if (pointSpeed > max(40.0 * sleepPointSpeed, 0.20))
        return 0u;
    const float localWakeSpeed = supportsSleeperFromBelow ? 2.0 * sleepPointSpeed : max(5.0 * sleepPointSpeed, 0.05);
    if (pointSpeed > localWakeSpeed)
        return 1u;
    return 2u;
}

void linkScenePair<let ContactEdge : bool>(uint world, uint2 bodies, bool touching,
                                          float4 proximity = float4(0.0))
{
    const ModelDimensions size = sceneDimensions[0];
    const uint base = world * size.state.z;
    const bool a = sceneBodies[bodies.x].dofs.y != 0;
    const bool b = sceneBodies[bodies.y].dofs.y != 0;
    const bool sleepingA = a && sceneActivity[base + bodies.x].group != NoIndex;
    const bool sleepingB = b && sceneActivity[base + bodies.y].group != NoIndex;
    if (!ContactEdge)
    {
        if (a)
            activity[base + bodies.x].quietAge.or(0x40000000u);
        if (b)
            activity[base + bodies.y].quietAge.or(0x40000000u);
        if (a && b)
        {
            linkTrees<false>(base, bodies.x, bodies.y);
            if (sleepingA || sleepingB)
                linkTrees<true>(base, bodies.x, bodies.y);
        }
        else if (a || b)
        {
            const uint movable = a ? bodies.x : bodies.y;
            const uint support = a ? bodies.y : bodies.x;
            if ((sleepingA || sleepingB) && sceneSupportMoves(world, support, size))
                activity[base + movable].wakeAge.min(0u);
        }
        return;
    }

    const bool supportMoves = (a != b) && sceneSupportMoves(world, a ? bodies.y : bodies.x, size);
    if (touching)
    {
        const float3 gravity = sceneGravity[world].xyz;
        const float gNorm = length(gravity);
        const float upDot = gNorm > 1.0e-6 ? dot(proximity.xyz, -gravity / gNorm) : 0.0;
        if (a)
        {
            if (b || supportMoves)
                activity[base + bodies.x].quietAge.or(0x40000000u);
            const bool bodyGravA = gNorm > 1.0e-6 && sceneBodies[bodies.x].subtreeMass.y < 0.999;
            if (!bodyGravA || upDot < -0.20)
            {
                const uint inc = (!b && !supportMoves) ? 1u : (sleepingB ? 0x400u : 0x100000u);
                activity[base + bodies.x].quietAge.add(inc);
            }
        }
        if (b)
        {
            if (a || supportMoves)
                activity[base + bodies.y].quietAge.or(0x40000000u);
            const bool bodyGravB = gNorm > 1.0e-6 && sceneBodies[bodies.y].subtreeMass.y < 0.999;
            if (!bodyGravB || upDot > 0.20)
            {
                const uint inc = (!a && !supportMoves) ? 1u : (sleepingA ? 0x400u : 0x100000u);
                activity[base + bodies.y].quietAge.add(inc);
            }
        }
    }
    const bool checkProximity = !touching && (constraintSettings[1].w & UncoupledProximitySleep) != 0u;
    if (checkProximity)
    {
        if (a && b)
        {
            recordProximityPeer(base + bodies.x, bodies.y);
            recordProximityPeer(base + bodies.y, bodies.x);
        }
        else if (a != b)
        {
            const uint movable = a ? bodies.x : bodies.y;
            const uint support = a ? bodies.y : bodies.x;
            const bool sleepingMovable = a ? sleepingA : sleepingB;
            if (supportMoves)
            {
                recordProximityPeer(base + movable, support);
            }
            else if (!sleepingMovable && proximity.w > 0.0)
            {
                const float h = asfloat(constraintSettings[2u + world].x);
                const float3 dir = a ? proximity.xyz : -proximity.xyz;
                if (proximityClosingTravel(world * size.state.y, sceneBodies[movable], dir, h, proximity.w) >= proximity.w)
                    recordProximityPeer(base + movable, support);
            }
        }
    }
    if (a && b)
    {
        // Only joints share a permanent sleep island; sleeping contacts link in the wake tree
        // while quiet boundary neighbors keep adjacent sleepers retired until real motion arrives.
        if (touching)
        {
            if (sleepingA != sleepingB)
            {
                const uint awake = sleepingA ? bodies.y : bodies.x;
                const uint sleeper = sleepingA ? bodies.x : bodies.y;
                const float3 gravity = sceneGravity[world].xyz;
                const float gNorm = length(gravity);
                bool supportsFromBelow = false;
                if (gNorm > 1.0e-6)
                {
                    const float upDot = dot(proximity.xyz, -gravity / gNorm);
                    supportsFromBelow = (awake == bodies.x && upDot > 0.50) ||
                                        (awake == bodies.y && upDot < -0.50);
                }
                const uint tier = awakeContactWakeTier(world, base, awake, size, supportsFromBelow);
                if (tier <= 1u)
                    activity[base + sleeper].wakeAge.min(tier);
            }
        }
        else if (sleepingA != sleepingB)
        {
            const uint awake = sleepingA ? bodies.y : bodies.x;
            const uint sleeper = sleepingA ? bodies.x : bodies.y;
            const uint tier = awakeContactWakeTier(world, base, awake, size, false);
            if (tier >= 2u)
                return;
            if (checkProximity && proximity.w > 0.0)
            {
                const float h = asfloat(constraintSettings[2u + world].x);
                const uint worldDofs = world * size.state.y;
                const float travel = proximityClosingTravel(worldDofs, sceneBodies[bodies.x], proximity.xyz, h,
                                                            proximity.w) +
                    proximityClosingTravel(worldDofs, sceneBodies[bodies.y], -proximity.xyz, h, proximity.w);
                if (travel < proximity.w)
                {
                    if (tier == 0u)
                    {
                        const uint previous = activity[base + awake].deferredSleeper.exchange(sleeper);
                        if (previous != NoIndex && previous != sleeper)
                            activity[base + previous].wakeAge.min(0u);
                    }
                    return;
                }
            }
            activity[base + sleeper].wakeAge.min(tier);
        }
    }
    else if (a || b)
    {
        const uint movable = a ? bodies.x : bodies.y;
        if ((sleepingA || sleepingB) && supportMoves)
            activity[base + movable].wakeAge.min(0u);
    }
}

void linkSceneContact(uint world, uint index, uint capacity)
{
    const Contact contact = contacts[world * capacity + index];
    const uint flags = contact.geometry.w;
    if ((flags & ContactConstraint) == 0 || (flags & (ContactProximity | ContactManifoldSupport)) == 0)
        return;
    const float gap = contact.tangentAdhesion.w == 0.0 ?
        contact.positionDistance.w - contact.normalMargin.w - contact.bitangent.w : 0.0;
    linkScenePair<true>(world, uint2(colliderTopology[contact.geometry.x].x, colliderTopology[contact.geometry.y].x),
                        (flags & ContactManifoldSupport) != 0, float4(contact.normalMargin.xyz, gap));
}

[shader("compute")]
[numthreads(ContactWorkGroupSize, 1, 1)]
void link_scene_contact_wakes(uint3 group : SV_GroupID, uint lane : SV_GroupIndex)
{
    const uint2 tile = resolveContactTile(group, ContactWakeWork, constraintSettings[1].z, ContactWorkGroupSize);
    if (tile.x == NoIndex)
        return;
    const uint capacity = constraintSettings[0].y;
    const uint index = tile.y + lane;
    if (index >= min(contactCounts[tile.x].load(), capacity))
        return;
    linkSceneContact(tile.x, index, capacity);
}

[shader("compute")]
[numthreads(64, 1, 1)]
void link_scene_joint_wakes(uint3 id : SV_DispatchThreadID)
{
    id = solverDispatchId(id);
    if (id.x < sceneJointModels[0].x && fixedDispatchWorldEnabled(id.y))
        linkScenePair<false>(id.y, sceneJointModels[1 + SceneJointWords * id.x].yz, true);
}

void collectSceneWake(uint3 id, ModelDimensions size)
{
    const uint base = id.y * size.state.z;
    const uint index = base + id.x;
    const SceneBodyActivity state = sceneActivity[index];
    const uint counts = activity[index].quietAge.load();
    const uint staticPts = counts & 0x3ffu;
    const uint sleepPts = (counts >> 10u) & 0x3ffu;
    const uint awakePts = (counts >> 20u) & 0x3ffu;
    const uint anySupport = uint((staticPts | sleepPts | awakePts) != 0u);
    const uint prevStatic = state.supports & 0x3ffu;
    const uint prevSleep = (state.supports >> 10u) & 0x3ffu;
    const uint prevAny = (state.supports >> 20u) & 1u;
    const bool lostSupport = state.group != NoIndex && state.supports != NoIndex &&
                             (staticPts < prevStatic || (sleepPts < prevSleep && awakePts == 0u) ||
                              (prevAny != 0u && anySupport == 0u));
    const uint deferred = activity[index].deferredSleeper.load();
    // Another constraint can drive either endpoint into the open gap this substep.
    if (deferred != NoIndex &&
        (activity[index].proximityPeer.load() != deferred + 1u ||
         activity[base + deferred].proximityPeer.load() != id.x + 1u ||
         (counts & 0x40000000u) != 0u || (activity[base + deferred].quietAge.load() & 0x40000000u) != 0u))
        activity[base + rootOf<true>(base, deferred)].wakeAge.min(0u);
    if (lostSupport)
        activity[index].wakeAge.min(1u);
    if (lostSupport || activity[index].wakeAge.load() == 0u)
    {
        const uint root = rootOf<true>(base, id.x);
        if (root != id.x)
            activity[base + root].wakeAge.min(0u);
    }
}

[shader("compute")]
[numthreads(64, 1, 1)]
void collect_scene_wakes(uint3 id : SV_DispatchThreadID)
{
    id = solverDispatchId(id);
    const ModelDimensions size = sceneDimensions[0];
    if (id.x < size.state.z && fixedDispatchWorldEnabled(id.y))
        collectSceneWake(id, size);
}

void resolveSceneWake(uint3 id, ModelDimensions size)
{
    const uint base = id.y * size.state.z;
    const uint index = base + id.x;
    SceneBodyActivity state = sceneActivity[index];
    const uint counts = activity[index].quietAge.exchange(NoIndex);
    activity[index].deferredSleeper.store(NoIndex);
    const uint staticPts = min(counts & 0x3ffu, 0x3ffu);
    const uint sleepPts = min((counts >> 10u) & 0x3ffu, 0x3ffu);
    const uint anySupport = uint((counts & 0x3fffffffu) != 0u);
    state.supports = staticPts | (sleepPts << 10u) | (anySupport << 20u);
    if (state.group != NoIndex &&
        (activity[index].wakeAge.load() <= 1u || activity[base + rootOf<true>(base, id.x)].wakeAge.load() == 0u))
    {
        state.group = NoIndex;
        state.marker = 0;
    }
    sceneActivity[index] = state;
    if (state.group != NoIndex)
    {
        const uint2 dofs = sceneBodies[id.x].dofs.xy;
        const uint first = id.y * size.state.y + dofs.x;
        for (uint dof = 0; dof < dofs.y; ++dof)
        {
            qacc[first + dof] = 0.0;
            previousAcceleration[first + dof] = 0.0;
            sceneSmoothForce[first + dof] = 0.0;
        }
    }
}

[shader("compute")]
[numthreads(64, 1, 1)]
void resolve_scene_wakes(uint3 id : SV_DispatchThreadID)
{
    id = solverDispatchId(id);
    const ModelDimensions size = sceneDimensions[0];
    if (id.x < size.state.z && fixedDispatchWorldEnabled(id.y))
        resolveSceneWake(id, size);
}

void syncSceneActivityStorage()
{
    __target_switch
    {
    case wgsl: __intrinsic_asm "storageBarrier()";
    default: DeviceMemoryBarrierWithGroupSync();
    }
}

groupshared Atomic<uint> wakeConeFlags;
groupshared uint wakeConeUniform;

uint loadWakeConeUniform(uint lane, uint value)
{
    if (lane == 0u)
        wakeConeUniform = value;
#ifdef INX_SHADER_TARGET_WGSL
    return workgroupUniformLoad(wakeConeUniform);
#else
    GroupMemoryBarrierWithGroupSync();
    const uint result = wakeConeUniform;
    GroupMemoryBarrierWithGroupSync();
    return result;
#endif
}

bool sleepingBodyWakes(uint base, uint body)
{
    return activity[base + body].wakeAge.load() <= 1u ||
           activity[base + rootOf<true>(base, body)].wakeAge.load() == 0u;
}

bool sleepingBodyEnergeticWake(uint base, uint body)
{
    return activity[base + body].wakeAge.load() == 0u ||
           activity[base + rootOf<true>(base, body)].wakeAge.load() == 0u;
}

// Expand energetic impacts by one additional contact hop so immediate backing
// bodies participate on the impact substep, then wake any supported load cone
// above woken sleepers without linking distant floor piles horizontally.
void propagateContactWakeCone(uint world, bool enabled, uint lane, ModelDimensions size)
{
    const uint nb = enabled ? size.state.z : 0u;
    const uint base = enabled ? world * size.state.z : 0u;
    if (lane == 0u)
        wakeConeFlags.store(0u);
    GroupMemoryBarrierWithGroupSync();

    uint anyWoken = 0u;
    for (uint body = lane; body < nb; body += ContactWorkGroupSize)
    {
        if (sceneBodies[body].dofs.y != 0u && sceneActivity[base + body].group != NoIndex &&
            sleepingBodyWakes(base, body))
            anyWoken = 1u;
    }
    if (anyWoken != 0u)
        wakeConeFlags.or(1u);
    GroupMemoryBarrierWithGroupSync();
    if (loadWakeConeUniform(lane, uint(enabled && wakeConeFlags.load() != 0u)) == 0u)
        return;

    const uint ng = constraintSettings[0].x;
    const uint capacity = constraintSettings[0].y;
    const uint count = min(contactCounts[world].load(), capacity);
    const uint contactBase = world * capacity;

    // Second undirected hop around energetic wakes (wakeAge == 0).
    for (uint index = lane; index < count; index += ContactWorkGroupSize)
    {
        const Contact contact = contacts[contactBase + index];
        const uint flags = contact.geometry.w;
        if ((flags & ContactConstraint) == 0u || (flags & ContactManifoldSupport) == 0u)
            continue;
        const uint2 bodies = uint2(colliderTopology[contact.geometry.x].x, colliderTopology[contact.geometry.y].x);
        const bool a = bodies.x != 0u && colliderTopology[ng + bodies.x].x != NoIndex;
        const bool b = bodies.y != 0u && colliderTopology[ng + bodies.y].x != NoIndex;
        if (!a || !b)
            continue;
        if (sceneActivity[base + bodies.x].group == NoIndex || sceneActivity[base + bodies.y].group == NoIndex)
            continue;
        const bool wakeA = sleepingBodyEnergeticWake(base, bodies.x);
        const bool wakeB = sleepingBodyEnergeticWake(base, bodies.y);
        if (wakeA && !wakeB)
            activity[base + bodies.y].wakeAge.min(1u);
        else if (wakeB && !wakeA)
            activity[base + bodies.x].wakeAge.min(1u);
    }
    syncSceneActivityStorage();

    const float3 gravity = sceneGravity[world].xyz;
    const float gravityNorm = length(gravity);
    if (loadWakeConeUniform(lane, uint(gravityNorm > 1.0e-6)) == 0u)
        return;
    const float3 up = -gravity / gravityNorm;

    for (uint pass = 0u; pass < 16u; ++pass)
    {
        if (lane == 0u)
            wakeConeFlags.store(0u);
        GroupMemoryBarrierWithGroupSync();

        uint localChanged = 0u;
        for (uint index = lane; index < count; index += ContactWorkGroupSize)
        {
            const Contact contact = contacts[contactBase + index];
            const uint flags = contact.geometry.w;
            if ((flags & ContactConstraint) == 0u || (flags & ContactManifoldSupport) == 0u)
                continue;
            const uint2 bodies = uint2(colliderTopology[contact.geometry.x].x, colliderTopology[contact.geometry.y].x);
            const bool a = bodies.x != 0u && colliderTopology[ng + bodies.x].x != NoIndex;
            const bool b = bodies.y != 0u && colliderTopology[ng + bodies.y].x != NoIndex;
            if (!a || !b)
                continue;
            if (sceneActivity[base + bodies.x].group == NoIndex || sceneActivity[base + bodies.y].group == NoIndex)
                continue;
            const float upDot = dot(contact.normalMargin.xyz, up);
            if (abs(upDot) <= 0.25)
                continue;
            const uint lower = upDot > 0.0 ? bodies.x : bodies.y;
            const uint upper = upDot > 0.0 ? bodies.y : bodies.x;
            if (sleepingBodyWakes(base, lower) && !sleepingBodyWakes(base, upper))
            {
                const uint prev = activity[base + upper].wakeAge.min(1u);
                if (prev > 1u)
                    localChanged = 1u;
            }
        }
        if (localChanged != 0u)
            wakeConeFlags.or(1u);
        syncSceneActivityStorage();
        GroupMemoryBarrierWithGroupSync();
        if (loadWakeConeUniform(lane, wakeConeFlags.load()) == 0u)
            break;
    }
}

void expandSceneContactWake<let IncludeImpactHop : bool>(uint world, uint index, uint capacity)
{
    const Contact contact = contacts[world * capacity + index];
    const uint flags = contact.geometry.w;
    if ((flags & ContactConstraint) == 0u || (flags & ContactManifoldSupport) == 0u)
        return;
    const uint ng = constraintSettings[0].x;
    const uint2 bodies = uint2(colliderTopology[contact.geometry.x].x, colliderTopology[contact.geometry.y].x);
    const bool a = bodies.x != 0u && colliderTopology[ng + bodies.x].x != NoIndex;
    const bool b = bodies.y != 0u && colliderTopology[ng + bodies.y].x != NoIndex;
    if (!a || !b)
        return;
    const uint base = world * sceneDimensions[0].state.z;
    if (sceneActivity[base + bodies.x].group == NoIndex || sceneActivity[base + bodies.y].group == NoIndex)
        return;
    if (IncludeImpactHop)
    {
        const bool energeticA = sleepingBodyEnergeticWake(base, bodies.x);
        const bool energeticB = sleepingBodyEnergeticWake(base, bodies.y);
        if (energeticA && !energeticB)
            activity[base + bodies.y].wakeAge.min(1u);
        else if (energeticB && !energeticA)
            activity[base + bodies.x].wakeAge.min(1u);
    }
    const float3 gravity = sceneGravity[world].xyz;
    const float gravityNorm = length(gravity);
    if (gravityNorm <= 1.0e-6)
        return;
    const float upDot = dot(contact.normalMargin.xyz, -gravity / gravityNorm);
    if (abs(upDot) <= 0.25)
        return;
    const uint lower = upDot > 0.0 ? bodies.x : bodies.y;
    const uint upper = upDot > 0.0 ? bodies.y : bodies.x;
    if (sleepingBodyWakes(base, lower))
        activity[base + upper].wakeAge.min(1u);
}

[shader("compute")]
[numthreads(ContactWorkGroupSize, 1, 1)]
void expand_tiled_impact_contact_wakes(uint3 group : SV_GroupID, uint lane : SV_GroupIndex)
{
    const uint2 tile = resolveContactTile(group, ContactWakeWork, constraintSettings[1].z, ContactWorkGroupSize);
    if (tile.x == NoIndex)
        return;
    const uint capacity = constraintSettings[0].y;
    const uint index = tile.y + lane;
    if (index < min(contactCounts[tile.x].load(), capacity))
        expandSceneContactWake<true>(tile.x, index, capacity);
}

[shader("compute")]
[numthreads(ContactWorkGroupSize, 1, 1)]
void expand_tiled_upward_contact_wakes(uint3 group : SV_GroupID, uint lane : SV_GroupIndex)
{
    const uint2 tile = resolveContactTile(group, ContactWakeWork, constraintSettings[1].z, ContactWorkGroupSize);
    if (tile.x == NoIndex)
        return;
    const uint capacity = constraintSettings[0].y;
    const uint index = tile.y + lane;
    if (index < min(contactCounts[tile.x].load(), capacity))
        expandSceneContactWake<false>(tile.x, index, capacity);
}

void propagateCompactSceneWakes<let HasJoints : bool, let HasContacts : bool, let Broken : bool>(uint3 group, uint lane)
{
    const uint world = solverDispatchId(group).y;
    const ModelDimensions size = sceneDimensions[0];
    const bool enabled = fixedDispatchWorldEnabled(world);
    const uint bodies = enabled ? size.state.z : 0;
    for (uint body = lane; body < bodies; body += ContactWorkGroupSize)
        beginSceneWake(uint3(body, world, 0), size);
    syncSceneActivityStorage();
    if (HasContacts && enabled)
    {
        const uint capacity = constraintSettings[0].y;
        const uint count = min(contactCounts[world].load(), capacity);
        for (uint index = lane; index < count; index += ContactWorkGroupSize)
            linkSceneContact(world, index, capacity);
    }
    if (HasJoints)
    {
        if (enabled && lane < sceneJointModels[0].x &&
            (!Broken || sceneJointState[world * sceneJointModels[0].x + lane].x == 0u))
            linkScenePair<false>(world, sceneJointModels[1 + SceneJointWords * lane].yz, true);
    }
    if (HasJoints || HasContacts)
        syncSceneActivityStorage();
    for (uint body = lane; body < bodies; body += ContactWorkGroupSize)
        collectSceneWake(uint3(body, world, 0), size);
    syncSceneActivityStorage();
    if (HasContacts)
    {
        propagateContactWakeCone(world, enabled, lane, size);
        syncSceneActivityStorage();
    }
    for (uint body = lane; body < bodies; body += ContactWorkGroupSize)
        resolveSceneWake(uint3(body, world, 0), size);
}

[shader("compute")]
[numthreads(64, 1, 1)]
void propagate_compact_scene_wakes(uint3 group : SV_GroupID, uint lane : SV_GroupIndex)
{
    propagateCompactSceneWakes<false, false, false>(group, lane);
}

[shader("compute")]
[numthreads(64, 1, 1)]
void propagate_compact_scene_joint_wakes(uint3 group : SV_GroupID, uint lane : SV_GroupIndex)
{
    propagateCompactSceneWakes<true, false, false>(group, lane);
}

[shader("compute")]
[numthreads(ContactWorkGroupSize, 1, 1)]
void propagate_compact_scene_contact_wakes(uint3 group : SV_GroupID, uint lane : SV_GroupIndex)
{
    propagateCompactSceneWakes<false, true, false>(group, lane);
}

[shader("compute")]
[numthreads(ContactWorkGroupSize, 1, 1)]
void propagate_compact_scene_contact_joint_wakes(uint3 group : SV_GroupID, uint lane : SV_GroupIndex)
{
    propagateCompactSceneWakes<true, true, false>(group, lane);
}

[shader("compute")]
[numthreads(64, 1, 1)]
void propagate_compact_watched_scene_joint_wakes(uint3 group : SV_GroupID, uint lane : SV_GroupIndex)
{
    propagateCompactSceneWakes<true, false, true>(group, lane);
}

[shader("compute")]
[numthreads(ContactWorkGroupSize, 1, 1)]
void propagate_compact_watched_scene_contact_joint_wakes(uint3 group : SV_GroupID, uint lane : SV_GroupIndex)
{
    propagateCompactSceneWakes<true, true, true>(group, lane);
}

[shader("compute")]
[numthreads(64, 1, 1)]
void link_watched_scene_joint_wakes(uint3 id : SV_DispatchThreadID)
{
    id = solverDispatchId(id);
    if (fixedDispatchWorldEnabled(id.y) && id.x < sceneJointModels[0].x &&
        sceneJointState[id.y * sceneJointModels[0].x + id.x].x == 0u)
        linkScenePair<false>(id.y, sceneJointModels[1 + SceneJointWords * id.x].yz, true);
}

bool includeSleepPoint(inout float4 sphere, float3 point, float limit)
{
    const float3 offset = point - sphere.xyz;
    const float squared = dot(offset, offset);
    if (squared <= sphere.w * sphere.w)
        return true;
    const float distance = sqrt(squared);
    const float radius = 0.5 * (sphere.w + distance);
    sphere.xyz += ((radius - sphere.w) / distance) * offset;
    sphere.w = radius;
    return radius <= limit;
}

bool beginsSleepObservation(uint world, float quietTime, float dt, uint substeps)
{
    // Keep the observation longer than the required quiet interval so a body
    // that settles between resets can qualify before the next aligned reset.
    const float period = min(ceil(2.0 * quietTime / (dt * float(substeps))), 2147483648.0);
    if (sceneFixedSteps[world] % max(1u, uint(period)) != 0u)
        return false;
    if (substeps == 1u)
        return true;
    uint count, stride;
    sceneFixedSteps.GetDimensions(count, stride);
    return sceneFixedSteps[count - 1u] == 0u;
}

void measureSceneQuiet(uint3 id)
{
    const ModelDimensions size = sceneDimensions[0];
    if (id.x >= size.state.z || !fixedDispatchWorldEnabled(id.y))
        return;
    const BodyModel body = worldBody(sceneBodies, id.y, id.x);
    const uint base = id.y * size.state.z;
    const uint index = base + id.x;
    const SceneBodyActivity state = sceneActivity[index];
    if (body.dofs.y == 0 || state.group != NoIndex)
        return;
    if (body.hierarchy.x != 0u || body.hierarchy.z != 1u || body.subtree.y > 1u ||
        sceneFreeJoints[body.hierarchy.y].indices.x != JointFree)
    {
        sceneActivity[index].marker = 0u;
        const uint root = rootOf<false>(base, id.x);
        activity[base + root].quietAge.min(0u);
        activity[base + root].deferredSleeper.min(0u);
        return;
    }
    const JointModel joint = sceneFreeJoints[body.hierarchy.y];
    const uint v = id.y * size.state.y + joint.indices.z;
    const uint p = id.y * size.state.x + joint.indices.y;
    const float3 origin = float3(scenePositions[p], scenePositions[p + 1u], scenePositions[p + 2u]);
    const float4 rotation = float4(scenePositions[p + 3u], scenePositions[p + 4u], scenePositions[p + 5u], scenePositions[p + 6u]);
    const float3 com = origin + rotateVector(body.inertialPosition.xyz, rotation);
    const float3 extents = body.sleepExtents.xyz;
    const float3 localA = extents.x < extents.y && extents.x <= extents.z
                             ? float3(0.0, extents.y, 0.0) : float3(extents.x, 0.0, 0.0);
    const float3 localB = extents.z < min(extents.x, extents.y)
                             ? float3(0.0, extents.y, 0.0) : float3(0.0, 0.0, extents.z);
    const float3 pointA = com + rotateVector(localA, rotation);
    const float3 pointB = com + rotateVector(localB, rotation);
    const float4 options = sceneSleepSettings[id.y];
    const float dt = sceneTimestep[id.y];
    bool unforced = true;
    for (uint dof = 0u; dof < 6u && unforced; ++dof)
        unforced = appliedForce[v + dof] == 0.0 && sceneCommandedForce[v + dof] == 0.0;

    float duration = 0.0;
    uint marker = 0u;
    if (unforced)
    {
        SceneSleepSpheres spheres = {float4(com, 0.0), float4(pointA, 0.0), float4(pointB, 0.0)};
        marker = SceneSleepObservationSeed;
        // Shared expiry prevents old motion in a few bodies from indefinitely
        // vetoing an otherwise quiet island. Each body still measures its own motion.
        if (state.marker != 0u)
        {
            SceneSleepSpheres observed = sceneSleepSpheres[index];
            const float limit = options.x * options.y;
            const float oldDuration = asfloat(state.marker & ~SceneSleepObservationSeed);
            if (!beginsSleepObservation(id.y, options.x, dt, uint(options.z)))
            {
                if (includeSleepPoint(observed.centerOfMass, com, limit) &&
                    includeSleepPoint(observed.surfaceA, pointA, limit) &&
                    includeSleepPoint(observed.surfaceB, pointB, limit))
                {
                    spheres = observed;
                    duration = min(options.x, oldDuration + dt);
                    marker = asuint(duration);
                }
            }
            else if (oldDuration >= 0.5 * options.x &&
                     includeSleepPoint(observed.centerOfMass, com, 0.5 * limit) &&
                     includeSleepPoint(observed.surfaceA, pointA, 0.5 * limit) &&
                     includeSleepPoint(observed.surfaceB, pointB, 0.5 * limit))
            {
                duration = oldDuration >= options.x ? options.x : 0.5 * options.x;
                marker = asuint(duration);
            }
        }
        sceneSleepSpheres[index] = spheres;
    }
    sceneActivity[index].marker = marker;
    const uint root = rootOf<false>(base, id.x);
    const uint quietBits = asuint(duration);
    activity[base + root].quietAge.min(quietBits);
    activity[base + root].deferredSleeper.min(quietBits);
}

void vetoSceneContactSleep(uint world, uint index, uint capacity)
{
    const Contact contact = contacts[world * capacity + index];
    const uint flags = contact.geometry.w;
    if ((flags & ContactConstraint) == 0u || (flags & ContactManifoldSupport) == 0u)
        return;
    const uint ng = constraintSettings[0].x;
    const uint2 bodies = uint2(colliderTopology[contact.geometry.x].x, colliderTopology[contact.geometry.y].x);
    const bool a = bodies.x != 0u && colliderTopology[ng + bodies.x].x != NoIndex;
    const bool b = bodies.y != 0u && colliderTopology[ng + bodies.y].x != NoIndex;
    const ModelDimensions size = sceneDimensions[0];
    const uint base = world * size.state.z;
    if (a && b)
    {
        const bool awakeA = sceneActivity[base + bodies.x].group == NoIndex;
        const bool awakeB = sceneActivity[base + bodies.y].group == NoIndex;
        if (awakeA && awakeB)
        {
            const uint rootA = rootOf<false>(base, bodies.x);
            const uint rootB = rootOf<false>(base, bodies.y);
            if (rootA != rootB)
            {
                const uint ageA = activity[base + rootA].quietAge.load();
                const uint ageB = activity[base + rootB].quietAge.load();
                activity[base + rootA].deferredSleeper.min(ageB);
                activity[base + rootB].deferredSleeper.min(ageA);
            }
        }
    }
    else if (a != b)
    {
        const uint movable = a ? bodies.x : bodies.y;
        const uint support = a ? bodies.y : bodies.x;
        if (sceneActivity[base + movable].group == NoIndex && sceneSupportMoves(world, support, size))
            activity[base + rootOf<false>(base, movable)].deferredSleeper.min(0u);
    }
}

[shader("compute")]
[numthreads(64, 1, 1)]
void veto_scene_contact_sleep(uint3 id : SV_DispatchThreadID)
{
    id = solverDispatchId(id);
    if (!fixedDispatchWorldEnabled(id.y))
        return;
    const uint capacity = constraintSettings[0].y;
    if (id.x < min(contactCounts[id.y].load(), capacity))
        vetoSceneContactSleep(id.y, id.x, capacity);
}

[shader("compute")]
[numthreads(ContactWorkGroupSize, 1, 1)]
void veto_tiled_scene_contact_sleep(uint3 group : SV_GroupID, uint lane : SV_GroupIndex)
{
    const uint2 tile = resolveContactTile(group, ContactWakeWork, constraintSettings[1].z, ContactWorkGroupSize);
    if (tile.x == NoIndex)
        return;
    const uint capacity = constraintSettings[0].y;
    const uint index = tile.y + lane;
    if (index >= min(contactCounts[tile.x].load(), capacity))
        return;
    vetoSceneContactSleep(tile.x, index, capacity);
}

void propagateUpwardContactSleepVeto(uint world, uint index, uint capacity)
{
    const float3 gravity = sceneGravity[world].xyz;
    const float gravityNorm = length(gravity);
    if (gravityNorm <= 1.0e-6)
        return;
    const Contact contact = contacts[world * capacity + index];
    const uint flags = contact.geometry.w;
    if ((flags & ContactConstraint) == 0u || (flags & ContactManifoldSupport) == 0u)
        return;
    const float upDot = dot(contact.normalMargin.xyz, -gravity / gravityNorm);
    if (abs(upDot) <= 0.35)
        return;
    const uint ng = constraintSettings[0].x;
    const uint2 bodies = uint2(colliderTopology[contact.geometry.x].x, colliderTopology[contact.geometry.y].x);
    const bool a = bodies.x != 0u && colliderTopology[ng + bodies.x].x != NoIndex;
    const bool b = bodies.y != 0u && colliderTopology[ng + bodies.y].x != NoIndex;
    if (!a || !b)
        return;
    const uint base = world * sceneDimensions[0].state.z;
    if (sceneActivity[base + bodies.x].group != NoIndex || sceneActivity[base + bodies.y].group != NoIndex)
        return;
    const uint lower = upDot > 0.0 ? bodies.x : bodies.y;
    const uint upper = upDot > 0.0 ? bodies.y : bodies.x;
    const uint rootLower = rootOf<false>(base, lower);
    const uint ageLower = activity[base + rootLower].deferredSleeper.load();
    if (ageLower >= asuint(sceneSleepSettings[world].x))
        return;
    const uint rootUpper = rootOf<false>(base, upper);
    if (rootLower != rootUpper)
        activity[base + rootUpper].deferredSleeper.min(ageLower);
}

[shader("compute")]
[numthreads(ContactWorkGroupSize, 1, 1)]
void propagate_tiled_upward_sleep_veto(uint3 group : SV_GroupID, uint lane : SV_GroupIndex)
{
    const uint2 tile = resolveContactTile(group, ContactWakeWork, constraintSettings[1].z, ContactWorkGroupSize);
    if (tile.x == NoIndex)
        return;
    const uint capacity = constraintSettings[0].y;
    const uint index = tile.y + lane;
    if (index < min(contactCounts[tile.x].load(), capacity))
        propagateUpwardContactSleepVeto(tile.x, index, capacity);
}

[shader("compute")]
[numthreads(64, 1, 1)]
void propagate_scene_upward_sleep_veto(uint3 id : SV_DispatchThreadID)
{
    id = solverDispatchId(id);
    if (!fixedDispatchWorldEnabled(id.y))
        return;
    const uint capacity = constraintSettings[0].y;
    if (id.x < min(contactCounts[id.y].load(), capacity))
        propagateUpwardContactSleepVeto(id.y, id.x, capacity);
}

[shader("compute")]
[numthreads(64, 1, 1)]
void measure_scene_quiet(uint3 id : SV_DispatchThreadID)
{
    measureSceneQuiet(solverDispatchId(id));
}

void finishSceneSleep<let HasStatus : bool>(uint3 id)
{
    const ModelDimensions size = sceneDimensions[0];
    if (id.x >= size.state.z || !fixedDispatchWorldEnabled(id.y) || (HasStatus && sceneStepStatus[id.y] != 0))
        return;
    const BodyModel body = worldBody(sceneBodies, id.y, id.x);
    const uint base = id.y * size.state.z;
    const uint index = base + id.x;
    if (body.dofs.y == 0 || sceneActivity[index].group != NoIndex)
        return;
    const uint root = rootOf<false>(base, id.x);
    const uint quietBits = activity[base + root].deferredSleeper.load();
    if (asfloat(quietBits) < sceneSleepSettings[id.y].x)
        return;
    sceneActivity[index].group = root;
    sceneActivity[index].supports = NoIndex;
    const uint v = id.y * size.state.y + body.dofs.x;
    for (uint dof = 0; dof < body.dofs.y; ++dof)
    {
        qvel[v + dof] = 0.0;
        previousAcceleration[v + dof] = 0.0;
    }
}

[shader("compute")]
[numthreads(64, 1, 1)]
void finish_scene_sleep(uint3 id : SV_DispatchThreadID)
{
    finishSceneSleep<false>(solverDispatchId(id));
}

[shader("compute")]
[numthreads(64, 1, 1)]
void finish_scene_contact_sleep(uint3 id : SV_DispatchThreadID)
{
    finishSceneSleep<true>(solverDispatchId(id));
}

void updateCompactSceneSleep<let HasStatus : bool>(uint3 group, uint lane)
{
    // Every island in this world fits in the same workgroup. Finish sleep
    // only after all bodies contributed their quiet ages to the roots.
    const uint world = solverDispatchId(group).y;
    const uint bodyCount = sceneDimensions[0].state.z;
    for (uint body = lane; body < bodyCount; body += 64)
        measureSceneQuiet(uint3(body, world, 0));
    syncSceneActivityStorage();
    for (uint body = lane; body < bodyCount; body += 64)
        finishSceneSleep<HasStatus>(uint3(body, world, 0));
}

[shader("compute")]
[numthreads(64, 1, 1)]
void update_compact_scene_sleep(uint3 group : SV_GroupID, uint lane : SV_GroupIndex)
{
    updateCompactSceneSleep<false>(group, lane);
}

[shader("compute")]
[numthreads(64, 1, 1)]
void update_compact_scene_contact_sleep(uint3 group : SV_GroupID, uint lane : SV_GroupIndex)
{
    updateCompactSceneSleep<true>(group, lane);
}
