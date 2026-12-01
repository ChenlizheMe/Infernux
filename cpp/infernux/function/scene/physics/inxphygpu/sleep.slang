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

// Header: tree, body, DOF and joint counts.
// Layout: tree table, body-to-tree table, DOF table and dependency count.
// Tree: first body, body count, first DOF and DOF count, followed by first joint,
// joint count and sleep eligibility. DOF records hold tree and velocity scale.
[[vk::binding(0, 0)]] StructuredBuffer<uint4> sleepModel;
[[vk::binding(1, 0)]] RWStructuredBuffer<uint2> treeSleep; // quiet steps, sleeping group root or NoIndex
[[vk::binding(2, 0)]] RWStructuredBuffer<TreeActivity> activity;
[[vk::binding(3, 0)]] RWStructuredBuffer<float> qvel;
[[vk::binding(4, 0)]] RWStructuredBuffer<float> qacc;
[[vk::binding(5, 0)]] StructuredBuffer<float> appliedForce;
[[vk::binding(6, 0)]] StructuredBuffer<SpatialMotion> appliedWrench;
[[vk::binding(7, 0)]] StructuredBuffer<uint> bodyMoved;
[[vk::binding(8, 0)]] StructuredBuffer<uint4> sleepSettings; // quiet steps required, tolerance (float bits)
[[vk::binding(9, 0)]] StructuredBuffer<Contact> contacts;
[[vk::binding(10, 0)]] RWStructuredBuffer<Atomic<uint>> contactCounts;
[[vk::binding(11, 0)]] StructuredBuffer<uint4> constraintSettings;
[[vk::binding(12, 0)]] StructuredBuffer<uint4> colliderTopology;
[[vk::binding(13, 0)]] RWStructuredBuffer<Atomic<uint>> rowCounts;
[[vk::binding(14, 0)]] RWStructuredBuffer<ConstraintRow> rows;
[[vk::binding(15, 0)]] RWStructuredBuffer<ConstraintColumn> columns;
[[vk::binding(16, 0)]] StructuredBuffer<uint2> treeDependencies;
[[vk::binding(17, 0)]] StructuredBuffer<uint> dependencyActive;
[[vk::binding(18, 0)]] RWStructuredBuffer<Atomic<uint>> awakeCounts; // total DOFs, joints and worlds
[[vk::binding(19, 0)]] RWStructuredBuffer<uint2> awakeDofs;
[[vk::binding(20, 0)]] RWStructuredBuffer<uint2> awakeJoints;
[[vk::binding(21, 0)]] RWStructuredBuffer<uint4> awakeDispatches;
[[vk::binding(22, 0)]] RWStructuredBuffer<float> qaccWarmstart;
[[vk::binding(23, 0)]] StructuredBuffer<uint4> solverDispatchLayout;
[[vk::binding(24, 0)]] RWStructuredBuffer<uint4> solverDispatches;
[[vk::binding(25, 0)]] RWStructuredBuffer<Atomic<uint>> awakeWorldFlags;
[[vk::binding(26, 0)]] RWStructuredBuffer<uint> awakeWorlds;
[[vk::binding(27, 0)]] StructuredBuffer<ModelDimensions> sceneDimensions;
[[vk::binding(28, 0)]] StructuredBuffer<BodyModel> sceneBodies;
[[vk::binding(29, 0)]] StructuredBuffer<uint> sceneFixedSteps;
[[vk::binding(30, 0)]] StructuredBuffer<PrescribedMotion> scenePrescribed;
[[vk::binding(31, 0)]] StructuredBuffer<uint4> sceneJointModels;
[[vk::binding(33, 0)]] StructuredBuffer<uint> sceneStepStatus;
[[vk::binding(34, 0)]] RWStructuredBuffer<SceneBodyActivity> sceneActivity;
[[vk::binding(35, 0)]] StructuredBuffer<float2> sceneSleepSettings;
[[vk::binding(36, 0)]] StructuredBuffer<float> sceneCommandedForce;
[[vk::binding(37, 0)]] StructuredBuffer<float> sceneTimestep;
[[vk::binding(38, 0)]] StructuredBuffer<float> scenePositions;
[[vk::binding(39, 0)]] StructuredBuffer<JointModel> sceneFreeJoints;
[[vk::binding(40, 0)]] RWStructuredBuffer<float> sceneSmoothForce;
[[vk::binding(41, 0)]] RWStructuredBuffer<float4> sceneSleepAnchors;

uint4 treeRange(uint tree)
{
    return sleepModel[sleepModel[1].x + 2 * tree];
}

uint4 treePolicy(uint tree)
{
    return sleepModel[sleepModel[1].x + 2 * tree + 1];
}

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

bool hasTreeActivity(uint world, uint tree, float tolerance, uint4 counts)
{
    if (treePolicy(tree).z == 0)
        return true;
    const uint4 range = treeRange(tree);
    for (uint i = 0; i < range.y; ++i)
    {
        const uint index = world * counts.y + range.x + i;
        const SpatialMotion wrench = appliedWrench[index];
        if (bodyMoved[index] != 0 || any(wrench.angular.xyz != 0.0) || any(wrench.linear.xyz != 0.0))
            return true;
    }
    const uint dofBase = world * counts.z;
    const uint dofTable = sleepModel[1].z;
    for (uint i = 0; i < range.w; ++i)
    {
        const uint dof = range.z + i;
        const float speed = qvel[dofBase + dof];
        const float scale = asfloat(sleepModel[dofTable + dof].y);
        if (appliedForce[dofBase + dof] != 0.0 ||
            (tolerance > 0.0 ? abs(scale * speed) >= tolerance : speed != 0.0))
            return true;
    }
    return false;
}

[shader("compute")]
[numthreads(64, 1, 1)]
void begin_tree_activity(uint3 id : SV_DispatchThreadID)
{
    const uint count = sleepModel[0].x;
    if (id.x >= count)
        return;
    const uint index = id.y * count + id.x;
    if (id.x == 0)
        awakeWorldFlags[id.y].store(0u);
    activity[index].wakeParent.store(id.x);
    activity[index].islandParent.store(id.x);
    activity[index].wakeAge.store(NoIndex);
    activity[index].quietAge.store(NoIndex);
}

[shader("compute")]
[numthreads(64, 1, 1)]
void link_sleeping_groups(uint3 id : SV_DispatchThreadID)
{
    const uint count = sleepModel[0].x;
    if (id.x >= count)
        return;
    const uint base = id.y * count;
    const uint root = treeSleep[base + id.x].y;
    if (root != NoIndex && root != id.x)
        linkTrees<true>(base, id.x, root);
}

[shader("compute")]
[numthreads(64, 1, 1)]
void link_contact_wakes(uint3 id : SV_DispatchThreadID)
{
    const uint4 limits = constraintSettings[0];
    if (id.x >= min(contactCounts[id.y].load(), limits.y))
        return;
    const Contact contact = contacts[id.y * limits.y + id.x];
    if ((contact.geometry.w & ContactConstraint) == 0)
        return;
    const uint4 counts = sleepModel[0];
    const uint bodies = sleepModel[1].y;
    const uint base = id.y * counts.x;
    const uint firstBody = colliderTopology[contact.geometry.x].x;
    const uint secondBody = colliderTopology[contact.geometry.y].x;
    const uint first = sleepModel[bodies + firstBody].x;
    const uint second = sleepModel[bodies + secondBody].x;
    if (first != NoIndex && second != NoIndex)
        linkTrees<true>(base, first, second);
    else if (first != NoIndex && bodyMoved[id.y * counts.y + secondBody] != 0)
        activity[base + first].wakeAge.store(0u);
    else if (second != NoIndex && bodyMoved[id.y * counts.y + firstBody] != 0)
        activity[base + second].wakeAge.store(0u);
}

[shader("compute")]
[numthreads(64, 1, 1)]
void link_constraint_islands(uint3 id : SV_DispatchThreadID)
{
    const uint4 limits = constraintSettings[0];
    const uint count = rowCounts[2 * id.y].load();
    if (id.x >= count || count > limits.z || rowCounts[2 * id.y + 1].load() > limits.w)
        return;
    const ConstraintRow row = rows[id.y * limits.z + id.x];
    const uint base = id.y * sleepModel[0].x;
    const uint dofTable = sleepModel[1].z;
    const uint firstColumn = id.y * limits.w + row.layout.x;
    uint first = NoIndex;
    for (uint i = 0; i < row.layout.y; ++i)
    {
        const uint tree = sleepModel[dofTable + columns[firstColumn + i].dof].x;
        if (first == NoIndex)
            first = tree;
        else if (tree != first)
        {
            linkTrees<true>(base, first, tree);
            linkTrees<false>(base, first, tree);
        }
    }
}

[shader("compute")]
[numthreads(64, 1, 1)]
void link_tree_dependencies(uint3 id : SV_DispatchThreadID)
{
    const uint count = sleepModel[1].w;
    if (id.x >= count)
        return;
    const uint enabled = dependencyActive[id.y * count + id.x];
    if (enabled == 0u)
        return;
    const uint2 trees = treeDependencies[id.x];
    const uint base = id.y * sleepModel[0].x;
    linkTrees<true>(base, trees.x, trees.y);
    if ((enabled & 2u) != 0)
        linkTrees<false>(base, trees.x, trees.y);
}

[shader("compute")]
[numthreads(64, 1, 1)]
void collect_tree_wakes(uint3 id : SV_DispatchThreadID)
{
    const uint4 counts = sleepModel[0];
    if (id.x >= counts.x)
        return;
    const uint base = id.y * counts.x;
    const uint index = base + id.x;
    const uint2 sleep = treeSleep[index];
    uint age = activity[index].wakeAge.load();
    if (sleep.y == NoIndex)
        age = min(age, sleep.x);
    else if (hasTreeActivity(id.y, id.x, 0.0, counts))
        age = 0;
    if (age != NoIndex)
        activity[base + rootOf<true>(base, id.x)].wakeAge.min(age);
}

[shader("compute")]
[numthreads(1, 1, 1)]
void clear_awake_work(uint3 id : SV_DispatchThreadID)
{
    awakeCounts[0].store(0u);
    awakeCounts[1].store(0u);
    awakeCounts[2].store(0u);
}

[shader("compute")]
[numthreads(64, 1, 1)]
void publish_awake_work(uint3 id : SV_DispatchThreadID)
{
    const uint4 counts = sleepModel[0];
    if (id.x >= counts.x)
        return;
    const uint base = id.y * counts.x;
    const uint index = base + id.x;
    const uint root = rootOf<true>(base, id.x);
    const uint age = activity[base + root].wakeAge.load();
    if (age == NoIndex)
        return;
    if (root == id.x && awakeWorldFlags[id.y].load() == 0u)
    {
        if (awakeWorldFlags[id.y].exchange(1u) == 0u)
            awakeWorlds[awakeCounts[2].add(1u)] = id.y;
    }
    if (treeSleep[index].y != NoIndex)
        treeSleep[index] = uint2(age, NoIndex);
    const uint4 range = treeRange(id.x);
    const uint2 joint = treePolicy(id.x).xy;
    const uint dofStart = awakeCounts[0].add(range.w);
    const uint jointStart = awakeCounts[1].add(joint.y);
    for (uint i = 0; i < range.w; ++i)
        awakeDofs[dofStart + i] = uint2(range.z + i, id.y);
    for (uint i = 0; i < joint.y; ++i)
        awakeJoints[jointStart + i] = uint2(joint.x + i, id.y);
}

[shader("compute")]
[numthreads(1, 1, 1)]
void emit_awake_dispatches(uint3 id : SV_DispatchThreadID)
{
    awakeDispatches[0] = linearDispatch<64>(awakeCounts[0].load());
    awakeDispatches[1] = linearDispatch<64>(awakeCounts[1].load());
}

[shader("compute")]
[numthreads(64, 1, 1)]
void emit_awake_solver_dispatches(uint3 id : SV_DispatchThreadID)
{
    uint count, stride;
    solverDispatchLayout.GetDimensions(count, stride);
    if (id.x >= count)
        return;
    uint4 dispatch = solverDispatchLayout[id.x];
    dispatch.y = awakeCounts[2].load();
    solverDispatches[id.x] = dispatch;
}

[shader("compute")]
[numthreads(64, 1, 1)]
void measure_tree_quiet(uint3 id : SV_DispatchThreadID)
{
    const uint4 counts = sleepModel[0];
    if (id.x >= counts.x)
        return;
    const uint base = id.y * counts.x;
    const uint index = base + id.x;
    const uint2 sleep = treeSleep[index];
    if (sleep.y != NoIndex)
        return;
    const uint2 options = sleepSettings[id.y].xy;
    const uint age = hasTreeActivity(id.y, id.x, asfloat(options.y), counts) ? 0 : min(sleep.x + 1, options.x);
    treeSleep[index].x = age;
    activity[base + rootOf<false>(base, id.x)].quietAge.min(age);
}

[shader("compute")]
[numthreads(64, 1, 1)]
void finish_tree_sleep(uint3 id : SV_DispatchThreadID)
{
    const uint4 counts = sleepModel[0];
    if (id.x >= counts.x)
        return;
    const uint base = id.y * counts.x;
    const uint index = base + id.x;
    const bool wasSleeping = treeSleep[index].y != NoIndex;
    if (!wasSleeping)
    {
        const uint root = rootOf<false>(base, id.x);
        if (activity[base + root].quietAge.load() < sleepSettings[id.y].x)
            return;
        treeSleep[index].y = root;
    }
    const uint4 range = treeRange(id.x);
    const uint dofBase = id.y * counts.z + range.z;
    for (uint i = 0; i < range.w; ++i)
    {
        qacc[dofBase + i] = 0.0;
        if (wasSleeping)
            qaccWarmstart[dofBase + i] = 0.0;
        else
            qvel[dofBase + i] = 0.0;
    }
}

// Scene bodies are independent free trees. Their active contact and joint
// edges use the same device union/find as articulated tree wakes.
void beginSceneWake(uint3 id, ModelDimensions size)
{
    const uint index = id.y * size.state.z + id.x;
    const uint2 dofs = sceneBodies[id.x].dofs.xy;
    SceneBodyActivity state = sceneActivity[index];
    bool awake = dofs.y != 0 && (state.group == NoIndex || state.jointEdited != 0u);
    if (state.jointEdited != 0u)
    {
        state.marker = 0u;
        state.jointEdited = 0u;
        sceneActivity[index] = state;
    }
    for (uint dof = 0; dof < dofs.y && !awake; ++dof)
        awake = appliedForce[id.y * size.state.y + dofs.x + dof] != 0.0;
    activity[index].wakeParent.store(min(id.x, state.group));
    activity[index].islandParent.store(id.x);
    activity[index].wakeAge.store(awake ? 0u : NoIndex);
    activity[index].quietAge.store(0u); // Counts supports until wake resolution.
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

void linkScenePair<let CountContacts : bool>(uint world, uint2 bodies)
{
    const ModelDimensions size = sceneDimensions[0];
    const uint base = world * size.state.z;
    const bool a = sceneBodies[bodies.x].dofs.y != 0;
    const bool b = sceneBodies[bodies.y].dofs.y != 0;
    if (CountContacts)
    {
        if (a)
            activity[base + bodies.x].quietAge.add(1u);
        if (b)
            activity[base + bodies.y].quietAge.add(1u);
    }
    const bool sleepingA = a && sceneActivity[base + bodies.x].group != NoIndex;
    const bool sleepingB = b && sceneActivity[base + bodies.y].group != NoIndex;
    if (a && b)
    {
        // Every constraint between dynamic bodies must stay within one solver island.
        linkTrees<false>(base, bodies.x, bodies.y);
        if (!CountContacts)
        {
            // Jointed pairs wake together.
            if (sleepingA || sleepingB)
                linkTrees<true>(base, bodies.x, bodies.y);
        }
        else if (sleepingA && sleepingB)
        {
            // Propagate lost-support wakes across connected sleeping stacks.
            linkTrees<true>(base, bodies.x, bodies.y);
        }
        else if (sleepingA && sceneActivity[base + bodies.y].marker == 0u)
        {
            // Only an actively moving or externally forced body wakes a sleeping neighbor.
            activity[base + bodies.x].wakeAge.store(0u);
        }
        else if (sleepingB && sceneActivity[base + bodies.x].marker == 0u)
        {
            activity[base + bodies.y].wakeAge.store(0u);
        }
    }
    else if (a || b)
    {
        const uint movable = a ? bodies.x : bodies.y;
        const uint support = a ? bodies.y : bodies.x;
        if ((sleepingA || sleepingB) && sceneSupportMoves(world, support, size))
            activity[base + movable].wakeAge.store(0u);
    }
}

void linkSceneContact(uint world, uint index, uint capacity)
{
    const Contact contact = contacts[world * capacity + index];
    if ((contact.geometry.w & ContactConstraint) != 0)
        linkScenePair<true>(world, uint2(colliderTopology[contact.geometry.x].x, colliderTopology[contact.geometry.y].x));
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
        linkScenePair<false>(id.y, sceneJointModels[1 + SceneJointWords * id.x].yz);
}

void collectSceneWake(uint3 id, ModelDimensions size)
{
    const uint base = id.y * size.state.z;
    const uint index = base + id.x;
    const SceneBodyActivity state = sceneActivity[index];
    const bool lostSupport = state.group != NoIndex && activity[index].quietAge.load() < state.supports;
    if (lostSupport || activity[index].wakeAge.load() == 0u)
    {
        const uint root = rootOf<true>(base, id.x);
        if (lostSupport || root != id.x)
            activity[base + root].wakeAge.store(0u);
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
    state.supports = activity[index].quietAge.exchange(NoIndex);
    if (state.group != NoIndex && activity[base + rootOf<true>(base, id.x)].wakeAge.load() == 0u)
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
            qaccWarmstart[first + dof] = 0.0;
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
            linkScenePair<false>(world, sceneJointModels[1 + SceneJointWords * lane].yz);
    }
    if (HasJoints || HasContacts)
        syncSceneActivityStorage();
    for (uint body = lane; body < bodies; body += ContactWorkGroupSize)
        collectSceneWake(uint3(body, world, 0), size);
    syncSceneActivityStorage();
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
        linkScenePair<false>(id.y, sceneJointModels[1 + SceneJointWords * id.x].yz);
}

void measureSceneQuiet(uint3 id)
{
    const ModelDimensions size = sceneDimensions[0];
    if (id.x >= size.state.z || !fixedDispatchWorldEnabled(id.y))
        return;
    const BodyModel body = worldBody(sceneBodies, id.y, id.x);
    const uint base = id.y * size.state.z;
    const uint index = base + id.x;
    activity[index].wakeAge.store(NoIndex);
    const SceneBodyActivity state = sceneActivity[index];
    if (body.dofs.y == 0 || state.group != NoIndex)
        return;
    if (body.hierarchy.x != 0u || body.hierarchy.z != 1u || body.subtree.y > 1u ||
        sceneFreeJoints[body.hierarchy.y].indices.x != JointFree)
    {
        sceneSleepAnchors[2u * index] = float4(0.0);
        sceneActivity[index].marker = 0u;
        activity[base + rootOf<false>(base, id.x)].quietAge.min(0u);
        return;
    }
    const JointModel joint = sceneFreeJoints[body.hierarchy.y];
    const uint v = id.y * size.state.y + joint.indices.z;
    const uint p = id.y * size.state.x + joint.indices.y;
    const float3 origin = float3(scenePositions[p], scenePositions[p + 1u], scenePositions[p + 2u]);
    const float4 rotation = float4(scenePositions[p + 3u], scenePositions[p + 4u], scenePositions[p + 5u], scenePositions[p + 6u]);
    const float3 spin = rotateVector(float3(qvel[v + 3u], qvel[v + 4u], qvel[v + 5u]), rotation);
    const float3 offset = rotateVector(body.inertialPosition.xyz, rotation);
    const float3 com = origin + offset;
    const float3 speed = float3(qvel[v], qvel[v + 1u], qvel[v + 2u]) + cross(spin, offset);
    const float bound = length(speed) + body.subtreeMass.z * length(spin);
    const float2 options = sceneSleepSettings[id.y];
    const float dt = sceneTimestep[id.y];
    bool unforced = true;
    for (uint dof = 0u; dof < 6u && unforced; ++dof)
        unforced = appliedForce[v + dof] == 0.0 && sceneCommandedForce[v + dof] == 0.0;

    // Track net world-space surface-point drift from a pose anchor over quietTime (options.x),
    // matching Jolt's bounding-sphere sleep detector. Zero-mean solver micro-vibrations in resting
    // contact stacks stay inside maxDrift = options.x * options.y regardless of instantaneous 1/dt
    // velocity jitter, while any body steadily moving or swinging past a turning point exits the
    // sphere before quietTime elapses and re-centers its anchor.
    const uint anchorSlot = 2u * index;
    const float maxDrift = options.x * options.y;
    const float warmupTime = 0.15 * options.x;
    const float4 prevAnchor = sceneSleepAnchors[anchorSlot];
    const float prevTimer = prevAnchor.w;
    // Detect external resets where body_controls or wake resolution cleared state.marker to 0.
    const bool externallyReset = prevTimer >= warmupTime && state.marker == 0u;

    float nextTimer = 0.0;
    uint duration = 0u;
    if (!unforced || (options.y <= 0.0 && bound > 0.0))
    {
        sceneSleepAnchors[anchorSlot] = float4(com, 0.0);
    }
    else if (prevTimer <= 0.0 || externallyReset)
    {
        nextTimer = min(options.x, dt);
        sceneSleepAnchors[anchorSlot] = float4(com, nextTimer);
        sceneSleepAnchors[anchorSlot + 1u] = rotation;
        if (bound <= options.y || nextTimer >= warmupTime)
            duration = asuint(nextTimer);
    }
    else
    {
        const float4 anchorRot = sceneSleepAnchors[anchorSlot + 1u];
        const float4 alignedRot = dot(rotation, anchorRot) < 0.0 ? -anchorRot : anchorRot;
        const float drift = length(com - prevAnchor.xyz) + body.subtreeMass.z * 2.0 * length(rotation - alignedRot);
        if (drift <= maxDrift)
        {
            nextTimer = min(options.x, prevTimer + dt);
            sceneSleepAnchors[anchorSlot] = float4(prevAnchor.xyz, nextTimer);
            if (bound <= options.y || nextTimer >= warmupTime)
                duration = asuint(nextTimer);
        }
        else
        {
            nextTimer = min(options.x, dt);
            sceneSleepAnchors[anchorSlot] = float4(com, nextTimer);
            sceneSleepAnchors[anchorSlot + 1u] = rotation;
            if (bound <= options.y)
                duration = asuint(nextTimer);
        }
    }
    sceneActivity[index].marker = duration;
    activity[base + rootOf<false>(base, id.x)].quietAge.min(duration);
}

void propagateContactQuietEdge(uint world, uint index, uint capacity, uint nb)
{
    const Contact contact = contacts[world * capacity + index];
    if ((contact.geometry.w & ContactConstraint) == 0u)
        return;
    const uint bodyA = colliderTopology[contact.geometry.x].x;
    const uint bodyB = colliderTopology[contact.geometry.y].x;
    if (sceneBodies[bodyA].dofs.y == 0u || sceneBodies[bodyB].dofs.y == 0u)
        return;
    const uint base = world * nb;
    const uint sleepA = sceneActivity[base + bodyA].group != NoIndex;
    const uint sleepB = sceneActivity[base + bodyB].group != NoIndex;
    if (sleepA && sleepB)
        return;
    const uint rootA = rootOf<false>(base, bodyA);
    const uint rootB = rootOf<false>(base, bodyB);
    const uint qa = sleepA ? NoIndex : activity[base + rootA].quietAge.load();
    const uint qb = sleepB ? NoIndex : activity[base + rootB].quietAge.load();
    if (!sleepA)
        activity[base + rootA].wakeAge.min(qb);
    if (!sleepB)
        activity[base + rootB].wakeAge.min(qa);
}

[shader("compute")]
[numthreads(ContactWorkGroupSize, 1, 1)]
void propagate_scene_contact_quiet(uint3 group : SV_GroupID, uint lane : SV_GroupIndex)
{
    const uint2 tile = resolveContactTile(group, ContactWakeWork, constraintSettings[1].z, ContactWorkGroupSize);
    if (tile.x == NoIndex || !fixedDispatchWorldEnabled(tile.x))
        return;
    const uint capacity = constraintSettings[0].y;
    const uint count = min(contactCounts[tile.x].load(), capacity);
    const uint index = tile.y + lane;
    if (index < count)
        propagateContactQuietEdge(tile.x, index, capacity, sceneDimensions[0].state.z);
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
    const uint quietBits = min(activity[base + root].quietAge.load(), activity[base + root].wakeAge.load());
    if (asfloat(quietBits) < sceneSleepSettings[id.y].x)
        return;
    sceneActivity[index].group = root;
    sceneSleepAnchors[2u * index].w = 0.0;
    const uint v = id.y * size.state.y + body.dofs.x;
    for (uint dof = 0; dof < body.dofs.y; ++dof)
    {
        qvel[v + dof] = 0.0;
        qaccWarmstart[v + dof] = 0.0;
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

void updateCompactSceneSleep<let HasStatus : bool, let HasContacts : bool>(uint3 group, uint lane)
{
    // Every island in this world fits in the same workgroup. Finish sleep
    // only after all bodies contributed their quiet ages to the roots.
    const uint world = solverDispatchId(group).y;
    const uint bodyCount = sceneDimensions[0].state.z;
    for (uint body = lane; body < bodyCount; body += 64)
        measureSceneQuiet(uint3(body, world, 0));
    syncSceneActivityStorage();
    if (HasContacts && fixedDispatchWorldEnabled(world))
    {
        const uint capacity = constraintSettings[0].y;
        const uint count = min(contactCounts[world].load(), capacity);
        for (uint i = lane; i < count; i += 64)
            propagateContactQuietEdge(world, i, capacity, bodyCount);
        syncSceneActivityStorage();
    }
    for (uint body = lane; body < bodyCount; body += 64)
        finishSceneSleep<HasStatus>(uint3(body, world, 0));
}

[shader("compute")]
[numthreads(64, 1, 1)]
void update_compact_scene_sleep(uint3 group : SV_GroupID, uint lane : SV_GroupIndex)
{
    updateCompactSceneSleep<false, false>(group, lane);
}

[shader("compute")]
[numthreads(64, 1, 1)]
void update_compact_scene_contact_sleep(uint3 group : SV_GroupID, uint lane : SV_GroupIndex)
{
    updateCompactSceneSleep<true, false>(group, lane);
}

[shader("compute")]
[numthreads(64, 1, 1)]
void update_compact_scene_contact_edge_sleep(uint3 group : SV_GroupID, uint lane : SV_GroupIndex)
{
    updateCompactSceneSleep<true, true>(group, lane);
}
