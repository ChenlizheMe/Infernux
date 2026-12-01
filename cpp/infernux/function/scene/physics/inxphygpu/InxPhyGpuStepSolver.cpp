// SPDX-FileCopyrightText: 2026 Infernux contributors
// SPDX-License-Identifier: Apache-2.0
//
// Sleep/wake graph propagation, constraint row emission, 3-tier primal CG island solver, and scene CCD builders.

#include "InxPhyGpuStepBuilder.h"

namespace infernux::physics::inxphygpu::detail
{

SceneCcdSlots PrepareSceneContinuousCollision(StepBuilder &b, const InxPhyGpuModel &model,
                                             const InxPhyGpuCollisionModel &collision,
                                             const InxPhyGpuContactSolver &solver, uint32_t impactCapacity,
                                             uint32_t positions)
{
    const ModelWords settings{impactCapacity, FloatWord(solver.linearCastThreshold),
                              FloatWord(solver.minimumRestitutionSpeed), collision.filterConnectedBodies};
    // Packed CCD table: settings, state/layout dimensions, section offsets,
    // factor layout, and body rows. Offsets address uint4 records; the embedded
    // ray records retain their relative offsets and sweep indices stay scalar.
    std::vector<ModelWords> table{settings, model.dimensions.state, model.dimensions.layout, {},
                                  {0, model.massFactors.layout[0], b.worlds, b.sceneMaterialStride}};
    table.insert(table.end(), model.sceneContinuousCollision.begin(), model.sceneContinuousCollision.end());
    const auto nb = model.dimensions.state[2];
    const auto ng = model.dimensions.layout[0];
    const auto &motions = model.sceneContinuousCollision;
    const bool sweepsDynamics = std::any_of(motions.begin(), motions.end(), [](const auto &row) { return row[2] >= 2; });
    bool angular = false;
    const size_t sourceOffset = 1u + 2u * size_t{nb};
    std::vector<uint32_t> sweepIndex(sourceOffset);
    for (uint32_t geom = 0; geom < ng; ++geom) {
        const uint32_t body = model.geometries[geom].indices[0];
        if (body < nb) {
            const size_t span = 1u + 2u * size_t{body};
            if (sweepIndex[span + 1u] == 0u)
                sweepIndex[span] = geom;
            sweepIndex[span + 1u] = geom + 1u;
        }
        if (body < motions.size() && (collision.pairRules[geom][2] & 2u) == 0) {
            const auto &row = motions[body];
            if (row[2] != 0)
                sweepIndex.push_back(geom);
            const auto kind = collision.shapes[geom].type[0];
            if (!angular && row[0] != NoModelIndex && (row[2] != 0 || sweepsDynamics) &&
                kind >= InxPhyGpuGeometryType::Sphere && kind <= InxPhyGpuGeometryType::Hull) {
                const auto &offset = model.geometries[geom].pose.position;
                const auto &center = model.bodies[body].inertiaPose.position;
                angular = kind != InxPhyGpuGeometryType::Sphere ||
                          b.worldBodiesVary ||
                          collision.bounds[geom].center != ModelVector{} ||
                          !std::equal(offset.begin(), offset.begin() + 3, center.begin());
            }
        }
    }
    sweepIndex[0] = static_cast<uint32_t>(sweepIndex.size() - sourceOffset);
    const auto index = BuildInxPhyGpuRayIndex(model, collision, b.ReferenceInitial());
    const auto tableOffset = [&]() {
        if (table.size() > UINT32_MAX / 4u)
            throw std::length_error("inxphygpu CCD table exceeds the shader address space");
        return static_cast<uint32_t>(table.size());
    };
    table[3][0] = tableOffset();
    table.insert(table.end(), index.records.begin(), index.records.end());
    table[3][1] = tableOffset();
    const auto sweepBase = table.size();
    table.resize(sweepBase + (sweepIndex.size() + 3u) / 4u);
    std::memcpy(table[sweepBase].data(), sweepIndex.data(), sweepIndex.size() * sizeof(uint32_t));

    const bool reduced = std::any_of(motions.begin(), motions.end(), [&](const auto &row) {
        return row[0] == NoModelIndex && row[1] != NoModelIndex && (sweepsDynamics || row[2] != 0);
    });
    if (!reduced)
        return {b.Shared("sceneCcdTable", table), NoModelIndex, index.nodeCount, index.refitSubtrees,
                index.refitRoot, impactCapacity, angular};

    table[3][2] = tableOffset();
    static_assert(sizeof(ModelJoint) == 3 * sizeof(ModelWords));
    const auto jointBase = table.size();
    table.resize(jointBase + 3 * model.joints.size());
    if (!model.joints.empty())
        std::memcpy(table[jointBase].data(), model.joints.data(), model.joints.size() * sizeof(ModelJoint));
    table[3][3] = tableOffset();
    for (const auto &dof : model.dofs)
        table.push_back(dof.indices);

    table[4][0] = tableOffset();
    const auto blockBase = table.size();
    table.resize(blockBase + model.dofs.size());
    const auto mapBlock = [&](uint32_t first, uint32_t count, uint32_t factorOffset, uint32_t kind) {
        for (uint32_t dof = first; dof < first + count; ++dof)
            table[blockBase + dof] = {first, count, factorOffset, kind};
    };
    constexpr uint32_t compactMassBlock = UINT32_MAX - 1u;
    for (const auto &block : model.massFactors.smallBlocks) {
        if (block[2] == compactMassBlock) {
            for (uint32_t dof = block[0]; dof < block[0] + block[1]; ++dof)
                mapBlock(dof, 1, 0, 1);
        } else {
            mapBlock(block[0], block[1], block[2], 2);
        }
    }
    for (const auto &block : model.massFactors.tiledBlocks)
        mapBlock(block[0], block[1], block[2], 2);
    for (uint32_t block = 0; block < model.massFactors.sparseBlockCount; ++block) {
        const auto offset = 4u + 4u * block;
        const auto &topology = model.massFactors.sparseTopology;
        mapBlock(topology[offset + 2u], topology[offset + 3u], model.massFactors.layout[1], 3);
    }
    tableOffset();

    const uint64_t stride = uint64_t{model.dimensions.state[0]} + 10 * uint64_t{model.dimensions.state[1]};
    angular = angular || std::any_of(model.bodies.begin() + 1, model.bodies.end(), [&](const auto &body) {
        if (body.hierarchy[0] == 0 || body.subtree[1] != 1 || body.hierarchy[2] != 1 ||
            model.joints[body.hierarchy[1]].indices[0] != static_cast<uint32_t>(ModelJointType::Hinge))
            return false;
        const auto &parent = model.bodies[body.hierarchy[0]];
        return parent.hierarchy[0] == 0 && parent.dofs[1] == 0;
    });
    SceneCcdSlots ccd{b.Shared("sceneCcdTable", table), b.Zero("sceneCcdCoordinates", stride * b.worlds),
                     index.nodeCount, index.refitSubtrees, index.refitRoot, impactCapacity, angular};
    b.Add("scene_ccd", "capture_scene_ccd_coordinates", model.dimensions.state[0],
          {{10, ccd.table, R}, {11, positions, R}, {30, ccd.work, RW}});
    return ccd;
}

void AddSceneContinuousCollision(StepBuilder &b, const InxPhyGpuModel &model, const InxPhyGpuCollisionModel &collision,
                                 const GeometrySlots &geometry, const ContactSlots &contacts, uint32_t stepSizes,
                                 const SceneCcdSlots &ccd, uint32_t bodies, uint32_t start, uint32_t positions,
                                 uint32_t velocities, uint32_t status, const BodyControlSlots &controls,
                                 uint32_t reportSlot, uint32_t factors, uint32_t inverse)
{
    const auto nb = model.dimensions.state[2];
    const auto ng = model.dimensions.layout[0];
    const auto motion = b.Slot(16 * uint64_t{nb} * b.worlds);
    constexpr uint64_t workers = 8, records = 1360, edges = 512;
    const auto scratch = b.Slot(4 * workers * records * b.worlds);
    const auto horizon = b.Slot(workers * edges * b.worlds);
    const auto ccdBvhBounds = b.Zero("sceneCcdBvhBounds", 8 * uint64_t{std::max(1u, ccd.rayNodeCount)} * b.worlds);

    b.Add("scene_ccd", "prepare_scene_ccd", nb,
          {{9, bodies, R},
           {10, ccd.table, R},
           {11, positions, R},
           {12, velocities, R},
           {13, start, R},
           {14, motion, W, true},
           {16, status, R},
           {18, controls.prescribed, R},
           {24, controls.fixedSteps, R},
           {25, stepSizes, R},
           {FixedWorldBinding, b.worldSelection, R}});

    if (ccd.work != NoModelIndex)
        b.Add("scene_ccd", "prepare_reduced_scene_ccd", 1,
              {{9, bodies, R}, {10, ccd.table, R}, {12, velocities, R}, {14, motion, RW}, {30, ccd.work, RW}},
              true);

    if (ccd.refitSubtrees != 0) {
        const auto addRefit = [&](uint32_t first, uint32_t count, bool complete) {
            const ModelWords options{ng, first, nb, ccd.angular};
            const auto slot = b.Seed(first == 0 ? "ccdRefitSubtrees" : "ccdRefitRoot", 4, &options);
            b.Add("ray_bvh_refit", "refit_ccd_bvh", count,
                  {{0, slot, R},
                   {1, geometry.bounds, R},
                   {2, ccd.table, R},
                   {3, ccdBvhBounds, RW, complete},
                   {5, geometry.geometries, R},
                   {6, bodies, R},
                   {7, motion, R}},
                  true);
        };
        addRefit(0, ccd.refitSubtrees, !ccd.refitRoot);
        if (ccd.refitRoot)
            addRefit(ccd.refitSubtrees, 1, true);
    }

    const bool reduced = ccd.work != NoModelIndex;
    constexpr uint64_t continuationRows = 26;
    const auto state = b.Slot(4 * continuationRows * b.worlds);
    const uint64_t gridWords = 4 * (uint64_t{ccd.impactCapacity} / 2 + 1);
    const std::array<uint32_t, 2> grids{b.Slot(gridWords, BufferUsageFlags::Indirect),
                                        b.Slot(gridWords, BufferUsageFlags::Indirect)};
    auto gridInit = b.Dispatch("scene_ccd", "init_scene_ccd_rounds", 1,
                               {{10, ccd.table, R}, {34, grids[0], W, true}, {35, grids[1], W, true}});
    gridInit.groupCountY = 1;
    b.dispatches.push_back(std::move(gridInit));

    const bool reporting = reportSlot != NoModelIndex;
    std::vector<Use> init{{10, ccd.table, R}, {14, motion, R}, {33, state, W, true}};
    if (reporting)
        init.push_back({15, reportSlot, W});
    b.dispatches.push_back(b.Bind("scene_ccd", reporting ? "init_scene_ccd_with_reports" : "init_scene_ccd",
                                  1, init, true));

    std::vector<Use> search{{2, geometry.shapes, R}, {9, bodies, R}, {10, ccd.table, R}, {14, motion, R},
                            {17, geometry.geometries, R}, {19, contacts.pairRules, R}, {20, geometry.data, R},
                            {28, ccdBvhBounds, R}, {33, state, RW}};
    std::vector<Use> impact{{2, geometry.shapes, R}, {5, contacts.materials, R}, {9, bodies, R}, {10, ccd.table, R},
                            {14, motion, reduced ? R : RW}, {17, geometry.geometries, R}, {19, contacts.pairRules, R},
                            {33, state, RW}};
    if (collision.hasJointSuppression) {
        search.push_back({26, b.sceneJointState, R});
        impact.push_back({26, b.sceneJointState, R});
    }
    auto linearSearch = search;
    linearSearch.push_back({21, scratch, W});
    linearSearch.push_back({22, horizon, W});
    const bool trackJoints = collision.hasJointSuppression;
    std::vector<ComputeWorkDispatch> roundPasses{
        b.Bind("scene_ccd", trackJoints ? "search_scene_ccd_with_joint_state" : "search_scene_ccd",
               1, linearSearch, true)};
    if (ccd.angular) {
        search.push_back({27, geometry.bounds, R});
        roundPasses.push_back(b.Bind("scene_ccd", trackJoints ? "search_scene_ccd_angular_with_joint_state"
                                                              : "search_scene_ccd_angular",
                                      1, search, true));
    }

    if (reduced) {
        roundPasses.push_back(b.Dispatch("scene_ccd", "advance_reduced_ccd", 1,
            {{10, ccd.table, R}, {14, motion, RW}, {30, ccd.work, RW}, {33, state, RW}}, true));
        const auto refresh = b.Dispatch("scene_ccd", "refresh_reduced_ccd", 1,
                                        {{9, bodies, R}, {10, ccd.table, R}, {14, motion, RW},
                                         {30, ccd.work, RW}, {33, state, R}}, true);
        const auto normal = b.Bind("scene_ccd", trackJoints ? "prepare_reduced_ccd_axis_with_joint_state"
                                                           : "prepare_reduced_ccd_axis",
                                   1, impact, true);
        const auto apply = b.Dispatch("scene_ccd", "apply_reduced_ccd_axis", 1,
                                      {{9, bodies, R}, {10, ccd.table, R}, {14, motion, RW}, {17, geometry.geometries, R},
                                       {30, ccd.work, RW}, {31, factors, R}, {32, inverse, R}, {33, state, RW}}, true);
        const auto friction = b.Dispatch("scene_ccd", "prepare_reduced_ccd_friction", 1,
                                         {{9, bodies, R}, {10, ccd.table, R}, {14, motion, R}, {17, geometry.geometries, R},
                                          {30, ccd.work, RW}, {33, state, RW}}, true);
        const auto velocity = b.Dispatch("scene_ccd", "refresh_reduced_ccd_velocity", 1,
                                         {{9, bodies, R}, {10, ccd.table, R}, {14, motion, RW}, {17, geometry.geometries, R},
                                          {30, ccd.work, R}, {33, state, R}}, true);
        roundPasses.insert(roundPasses.end(), {refresh, normal, apply, friction, apply, velocity});
    } else {
        roundPasses.push_back(b.Dispatch("scene_ccd", "advance_free_ccd", 1,
            {{10, ccd.table, R}, {14, motion, RW}, {33, state, RW}}, true));
        roundPasses.push_back(b.Bind("scene_ccd", trackJoints ? "resolve_free_ccd_with_joint_state" : "resolve_free_ccd",
                                      1, impact, true));
    }

    std::vector<Use> finish{{9, bodies, R}, {10, ccd.table, R}, {14, motion, RW}, {17, geometry.geometries, R},
                            {33, state, RW}};
    if (reporting)
        finish.push_back({15, reportSlot, W});
    finish.push_back({34, grids[1], RW});
    const auto finishName = reporting ? "finish_scene_ccd_with_reports" : "finish_scene_ccd";
    const auto finishEven = b.Bind("scene_ccd", finishName, 1, finish, true);
    finish.back().slot = grids[0];
    const auto finishOdd = b.Bind("scene_ccd", finishName, 1, finish, true);
    for (uint32_t round = 0; round <= ccd.impactCapacity; ++round) {
        const auto odd = round % 2;
        const ComputeWorkRange grid{grids[odd], uint64_t{round / 2} * sizeof(ModelWords),
                                    ComputeIndirectArguments::ByteSize};
        const auto append = [&](ComputeWorkDispatch pass) {
            pass.indirectArguments = grid;
            b.dispatches.push_back(std::move(pass));
        };
        for (const auto &pass : roundPasses)
            append(pass);
        append(odd ? finishOdd : finishEven);
    }
    b.Add("scene_ccd", "publish_scene_ccd", nb,
          {{9, bodies, R},
           {10, ccd.table, R},
           {11, positions, RW},
           {12, velocities, RW},
           {14, motion, R},
           {16, status, RW},
           {23, controls.activity, RW}});
    if (reduced)
        b.Add("scene_ccd", "publish_reduced_scene_ccd", model.dimensions.state[3],
              {{9, bodies, R}, {10, ccd.table, R}, {11, positions, RW}, {12, velocities, RW},
               {14, motion, R}, {23, controls.activity, RW}, {30, ccd.work, R}});
}

BodyControlSlots BindBodyControls(StepBuilder &b, const InxPhyGpuModel &model, uint32_t capacity, bool multiple)
{
    if (capacity > MaxBodyCommands)
        throw std::length_error("inxphygpu body commands exceed the shader address space");
    const auto prescribedRows = uint64_t{model.dimensions.layout[1]} + model.bodies.front().dofs[3];
    const ModelWords awake{0, NoModelIndex, 0, 0};
    return {b.Slot(4 * (uint64_t{capacity} + 1), BufferUsageFlags::TransferDestination),
            b.Slot(12 * uint64_t{capacity}, BufferUsageFlags::TransferDestination),
            b.Zero("commandedForce", uint64_t{model.dimensions.state[1]} * b.worlds),
            b.Slot(SavedMotionWords * uint64_t{capacity}),
            b.SeedWorlds("prescribedMotion", std::max(uint64_t{1}, prescribedRows), model.initial,
                         &InxPhyGpuWorldInitialState::kinematicMotion),
            b.Zero("acceptedFixedSteps", uint64_t{b.worlds} + uint32_t(multiple)),
            b.Seed("bodyActivity", awake.size(), awake.data(), b.worlds * model.dimensions.state[2]),
            b.Zero("pendingWrenches", 6 * uint64_t{b.worlds} * model.dimensions.state[2])};
}

void InitializeWeights(StepBuilder &b, const InxPhyGpuModel &model, const ReferenceWeights &ref)
{
    const auto factorization = BuildInxPhyGpuReferenceMassFactors(model);
    const auto layout = b.Seed("referenceFactorLayout", 4, &factorization.layout);
    const auto sparse = b.Shared("referenceSparseMassTopology", factorization.sparseTopology);
    const auto packed = model.dimensions.layout[3];
    const auto factors = b.Slot(packed);
    const auto inverseDiagonal = b.Slot(model.dimensions.state[1]);
    const auto inverse = b.Slot(packed);
    const auto add = [&](ComputeWorkDispatch dispatch) {
        dispatch.groupCountY = 1;
        b.initialize.push_back(std::move(dispatch));
    };
    auto factor = b.Dispatch("mass_solve", "factor_sparse_mass", factorization.sparseBlockCount,
                             {{0, ref.dimensions, R},
                              {1, layout, R},
                              {5, sparse, R},
                              {9, ref.dofs, R},
                              {10, ref.mass, R},
                              {11, factors, W, true},
                              {12, inverseDiagonal, W, true}},
                             true);
    factor.bindings[4].range.byteSize /= b.worlds;
    add(std::move(factor));
    add(b.Dispatch(
        "mass_solve", "reference_mass_inverse", factorization.sparseBlockCount,
        {{5, sparse, R}, {9, ref.dofs, R}, {11, factors, R}, {12, inverseDiagonal, R}, {18, inverse, W, true}}, true));
    auto weight = b.Dispatch("mass_solve", "reference_contact_weights", model.dimensions.state[2],
                             {{0, ref.dimensions, R},
                              {9, ref.dofs, R},
                              {18, inverse, R},
                              {19, ref.topology, RW},
                              {20, ref.centeredDof, R},
                              {21, ref.inertiaFrames, R},
                              {22, ref.subtreeCom, R}});
    for (const uint32_t binding : {4u, 5u, 6u})
        weight.bindings[binding].range.byteSize /= b.worlds;
    add(std::move(weight));
}

void AddSceneWakeWork(StepBuilder &b, const InxPhyGpuModel &model, const ContactDynamics &dyn,
                      const SceneWakeWork &work, const ContactSlots *stream, ContactWorkSlots contactWork,
                      uint32_t settings, uint32_t topology, uint32_t joints, bool compactContacts)
{
    const auto nb = model.dimensions.state[2];
    const auto state = work.control->activity;
    const auto groups = work.groups;
    const auto jointCount = joints == NoModelIndex ? 0 : model.sceneJoints[0][0];
    // A bounded scene can resolve its complete wake graph in one workgroup.
    if (compactContacts || (!stream && nb <= CompactSceneActivityWidth && jointCount <= CompactSceneActivityWidth)) {
        std::vector<Use> bindings{{34, state, RW},          {2, groups, RW},          {5, work.applied, R},
                                  {27, dyn.motionModel, R}, {28, dyn.bodyModel, R},   {4, dyn.smoothAcceleration, RW},
                                  {22, dyn.warmstart, RW},  {40, dyn.smoothForce, RW}};
        if (compactContacts || jointCount != 0)
            bindings.insert(bindings.end(), {{29, work.control->fixedSteps, R}, {30, work.control->prescribed, R}});
        if (jointCount != 0)
            bindings.push_back({31, joints, R});
        if (b.sceneJointState != NoModelIndex)
            bindings.push_back({50, b.sceneJointState, R});
        if (compactContacts)
            bindings.insert(bindings.end(),
                            {{9, stream->records, R}, {10, stream->counts, R}, {11, settings, R}, {12, topology, R}});
        const auto *entry =
            compactContacts
                ? (jointCount ? "propagate_compact_scene_contact_joint_wakes" : "propagate_compact_scene_contact_wakes")
                : (jointCount ? "propagate_compact_scene_joint_wakes" : "propagate_compact_scene_wakes");
        if (b.sceneJointState != NoModelIndex)
            entry = compactContacts ? "propagate_compact_watched_scene_contact_joint_wakes"
                                    : "propagate_compact_watched_scene_joint_wakes";
        b.dispatches.push_back(b.BindSelected("sleep", entry, 1, std::move(bindings), true));
        return;
    }
    b.dispatches.push_back(b.BindSelected(
        "sleep", "begin_scene_wakes", nb,
        {{34, state, RW}, {2, groups, RW}, {5, work.applied, R}, {27, dyn.motionModel, R}, {28, dyn.bodyModel, R}}));
    if (stream || jointCount != 0) {
        std::vector<Use> edges{{34, state, R},
                               {2, groups, RW},
                               {27, dyn.motionModel, R},
                               {28, dyn.bodyModel, R},
                               {29, work.control->fixedSteps, R},
                               {30, work.control->prescribed, R}};
        if (stream) {
            auto contactEdges = edges;
            contactEdges.insert(contactEdges.end(), {{9, stream->records, R},
                                                     {10, stream->counts, R},
                                                     {11, settings, R},
                                                     {12, topology, R},
                                                     {44, contactWork.offsets, R}});
            auto contacts = b.Bind("sleep", "link_scene_contact_wakes", 1, contactEdges);
            SetContactWorkGrid(contacts, contactWork, ContactWakeWork);
            b.dispatches.push_back(std::move(contacts));
        }
        if (jointCount != 0) {
            edges.push_back({31, joints, R});
            if (b.sceneJointState != NoModelIndex)
                edges.push_back({50, b.sceneJointState, R});
            b.dispatches.push_back(b.BindSelected("sleep", b.sceneJointState != NoModelIndex
                ? "link_watched_scene_joint_wakes" : "link_scene_joint_wakes", jointCount, std::move(edges)));
        }
    }
    b.dispatches.push_back(b.BindSelected("sleep", "collect_scene_wakes", nb,
                                          {{34, state, R}, {2, groups, RW}, {27, dyn.motionModel, R}}));
    b.dispatches.push_back(b.BindSelected("sleep", "resolve_scene_wakes", nb,
                                          {{34, state, RW},
                                           {2, groups, RW},
                                           {4, dyn.smoothAcceleration, RW},
                                           {22, dyn.warmstart, RW},
                                           {27, dyn.motionModel, R},
                                           {28, dyn.bodyModel, R},
                                           {40, dyn.smoothForce, RW}}));
}

namespace
{

constexpr uint32_t LocalCgDofLimit = 768;
constexpr uint32_t SuperIslandMaxLocalBlocks = 128;
constexpr uint32_t CompactWorldCgDofLimit = 192;
constexpr uint32_t LocalCgStorageBindings = 18;
constexpr uint32_t CooperativeCgWorkgroupStorage = 28 * 1024;
constexpr uint32_t CooperativeIslandStorageBindings = 16;
constexpr uint32_t FusedLocalAdvanceStorageBindings = 28;
constexpr uint32_t LocalIslandPlanBlocks = 85;
constexpr uint32_t CompactContactWakeBindings = 15;
constexpr uint32_t TiledContactRowBindings = 14;
constexpr uint32_t FullSearchStorageBindings = 14;
constexpr uint32_t LineSearchApplyStorageBindings = 11;

struct ConstraintSolverConfig
{
    uint32_t nv = 0;
    uint32_t nb = 0;
    uint32_t ng = 0;
    uint32_t rows = 0;
    uint32_t columns = 0;
    uint32_t contacts = 0;
    uint32_t maxStorageBuffers = 0;
    uint32_t mergeLevels = 0;
    uint32_t rowPhase = 0;
    uint32_t islandBlocks = 0;
    uint32_t largeIslandDofs = 0;
    uint64_t islandPlanWords = 0;
    uint64_t globalIslandScratch = 0;
    bool hasArticulatedBodies = false;
    bool detectContacts = false;
    bool compactContactWake = false;
    bool singleTileContactRows = false;
    bool buildWithPrescribedMotion = false;
    bool tiledContactRows = false;
    bool islandCg = false;
    bool localCg = false;
    bool compactSceneCg = false;
    bool fuseLocalSceneSolveAndAdvance = false;
    bool tiledIslandPlan = false;
    bool needsGlobalCgScratch = false;
    std::vector<uint32_t> lockedBodies;
    ModelWords worldDefaults{};
    uint32_t settings = NoModelIndex;
    uint32_t contactTopology = NoModelIndex;
    uint32_t remainingIslands = NoModelIndex;
    uint32_t islandDispatch = NoModelIndex;
    ContactWorkSlots contactWork{};
    uint32_t counters = NoModelIndex;
    uint32_t reservations = NoModelIndex;
    uint32_t rowStore = NoModelIndex;
    uint32_t jointRows = NoModelIndex;
    uint32_t columnStore = NoModelIndex;
    uint32_t transposeAddress = NoModelIndex;
    uint32_t transposeEntries = NoModelIndex;
    uint32_t constraintState = NoModelIndex;
    uint32_t acceleration = NoModelIndex;
    uint32_t history = NoModelIndex;
    uint32_t opt = NoModelIndex;
    uint32_t indirectSlot = NoModelIndex;
    uint32_t directionIndirect = NoModelIndex;
    uint32_t activeWorlds = NoModelIndex;
    uint32_t islandWork = NoModelIndex;
    uint32_t massTopology = NoModelIndex;
    uint32_t worldState = NoModelIndex;
    uint32_t gradient = NoModelIndex;
    uint32_t preconditioned = NoModelIndex;
    uint32_t products = NoModelIndex;
    uint32_t status = NoModelIndex;
    uint32_t hessianFactors = NoModelIndex;
    std::vector<ComputeWorkDispatch> precondition;
};

ConstraintSolverConfig BuildConstraintSolverConfig(
    StepBuilder &b, const InxPhyGpuModel &model, const ContactSlots &stream,
    InxPhyGpuCollisionCapacity capacity, const InxPhyGpuContactSolver &solver, float timestep,
    const ContactDynamics &dyn, const rhi::DeviceLimits &deviceLimits, const SceneWakeWork &wake,
    uint32_t sceneJoints, SweptContactReports swept, bool independentScene)
{
    ConstraintSolverConfig cfg{};
    cfg.nv = model.dimensions.state[1];
    cfg.nb = model.dimensions.state[2];
    cfg.ng = model.dimensions.layout[0];
    cfg.maxStorageBuffers = deviceLimits.maxStorageBuffersPerStage;
    if (solver.rowsPerWorld == 0 || solver.columnsPerWorld == 0 || solver.iterations == 0 || solver.lineIterations == 0)
        throw std::invalid_argument("inxphygpu contact response requires nonzero solver limits");

    for (uint32_t index = 1; index < cfg.nb; ++index) {
        const auto &body = model.bodies[index];
        const bool independentJoint =
            body.dofs[1] == 0 ? body.hierarchy[2] == 0
                              : body.hierarchy[2] == 1 && model.joints[body.hierarchy[1]].indices[0] ==
                                                              static_cast<uint32_t>(ModelJointType::Free);
        if (body.hierarchy[0] != 0 || !independentJoint)
            cfg.hasArticulatedBodies = true;
    }

    uint64_t rowCapacity = solver.rowsPerWorld + model.jointConstraints.size();
    uint64_t columnCapacity = solver.columnsPerWorld + model.jointConstraints.size() * 3ull;
    for (uint32_t row = 1; row < cfg.nb; ++row) {
        const auto &body = model.bodies[row];
        const auto mask = body.subtree[3];
        if (!mask || !body.dofs[1])
            continue;
        cfg.lockedBodies.push_back(row);
        for (uint32_t axis = 0; axis < 6; ++axis) {
            if (mask & (1u << axis)) {
                ++rowCapacity;
                columnCapacity += body.dofs[1];
            }
        }
    }
    if (rowCapacity > UINT32_MAX || columnCapacity > UINT32_MAX)
        throw std::length_error("inxphygpu constraint capacity exceeds its device index range");
    cfg.rows = static_cast<uint32_t>(rowCapacity);
    cfg.columns = static_cast<uint32_t>(columnCapacity);
    cfg.contacts = capacity.contactsPerWorld;
    cfg.detectContacts = stream.rowGrid != NoModelIndex;
    const auto sceneJointCount = sceneJoints == NoModelIndex ? 0u : model.sceneJoints[0][0];
    cfg.compactContactWake = wake.control && cfg.detectContacts && cfg.contacts <= 4 * ContactSortTileSize &&
                             cfg.nb <= 2 * CompactSceneActivityWidth &&
                             sceneJointCount <= CompactSceneActivityWidth &&
                             cfg.maxStorageBuffers >= CompactContactWakeBindings + (sceneJointCount != 0) +
                                                          (b.sceneJointState != NoModelIndex) + (b.worlds > 1);
    cfg.singleTileContactRows = wake.control && cfg.detectContacts && cfg.contacts <= ContactSortTileSize;
    cfg.buildWithPrescribedMotion = dyn.prescribedMotion != NoModelIndex;
    cfg.tiledContactRows = cfg.detectContacts && cfg.contacts > 4 * ContactSortTileSize &&
                           cfg.maxStorageBuffers >= TiledContactRowBindings + 2 * cfg.buildWithPrescribedMotion;
    for (uint64_t width = ContactSortTileSize; width < cfg.contacts; width *= 2)
        ++cfg.mergeLevels;
    cfg.rowPhase = cfg.tiledContactRows ? ContactMergeWork + cfg.mergeLevels : 0;

    constexpr uint32_t ellipticCone = 1u;
    constexpr uint32_t implicitContactStabilization = 16u;
    constexpr uint32_t coulombFriction = 32u;
    const uint32_t sceneContactFlags =
        ellipticCone | (wake.control ? implicitContactStabilization | coulombFriction : 0u);
    cfg.worldDefaults = {FloatWord(timestep), FloatWord(1.0f / std::sqrt(solver.impedanceRatio)),
                         FloatWord(solver.tolerance), FloatWord(solver.lineTolerance)};
    std::vector<ModelWords> config(b.worlds + 4, cfg.worldDefaults);
    config[0] = {cfg.ng, cfg.contacts, cfg.rows, cfg.columns};
    config[1] = {cfg.nb, cfg.nv, b.worlds, sceneContactFlags};
    config[b.worlds + 2] = {swept.capacity, capacity.candidatesPerWorld, cfg.rowPhase,
                            FloatWord(solver.maxPenetrationRecovery)};
    config[b.worlds + 3] = {FloatWord(solver.maxDepenetrationVelocity), 0u, 0u, 0u};
    cfg.settings = b.Shared("constraintSettings", config);

    std::vector<ModelWords> topology(uint64_t{cfg.ng} + cfg.nb);
    for (uint32_t geom = 0; geom < cfg.ng; ++geom) {
        const auto body = model.geometries[geom].indices[0];
        topology[geom][0] = body;
        const auto &row = model.bodies[body];
        topology[geom][1] =
            row.dofs[2] != 0 ? model.dimensions.layout[1] + row.dofs[2] - 1 : model.bodies[row.subtree[0]].hierarchy[3];
    }
    topology[cfg.ng] = {NoModelIndex, 0, 0, cfg.nb};
    for (uint32_t body = 1; body < cfg.nb; ++body) {
        const auto &record = model.bodies[body];
        const auto lastDof =
            record.dofs[1] != 0 ? record.dofs[0] + record.dofs[1] - 1 : topology[cfg.ng + record.hierarchy[0]][0];
        uint32_t weight = 0u;
        if (independentScene && lastDof != NoModelIndex) {
            const float effectiveMass = record.inertiaMass[3] > 1e-6f
                                            ? record.inertiaMass[3]
                                            : std::max(1e-3f, model.bodies[record.subtree[0]].subtreeMass[0]);
            weight = FloatWord(1.0f / effectiveMass);
        }
        topology[cfg.ng + body] = {lastDof, record.subtree[0], weight, record.subtree[1]};
    }
    cfg.contactTopology = b.worldBodiesVary
        ? b.BindWorldTable("contactTopology", topology, [&](uint32_t world) {
              const auto &bodies = b.WorldParameters(world).bodies;
              auto rows = topology;
              for (uint32_t body = 1; body < cfg.nb; ++body) {
                  const auto &record = bodies[body];
                  auto &row = rows[cfg.ng + body];
                  if (row[0] == NoModelIndex)
                      continue;
                  const float mass = record.inertiaMass[3] > 1e-6f ? record.inertiaMass[3]
                      : std::max(1e-3f, bodies[record.subtree[0]].subtreeMass[0]);
                  row[2] = FloatWord(1.0f / mass);
              }
              return rows;
          })
        : b.Shared("contactTopology", topology);

    const bool supportsCooperativeCg = deviceLimits.maxComputeWorkgroupStorageSize >= CooperativeCgWorkgroupStorage;
    const bool packedLocalCg = wake.control && b.worlds > 1 && model.sceneBodyMotion.empty();
    const auto &massFactors = model.massFactors;
    cfg.islandBlocks = static_cast<uint32_t>(massFactors.smallBlocks.size());
    const bool smallMassBlocks = massFactors.tiledBlocks.empty() && massFactors.sparseBlockCount == 0;
    const bool preferDirectLocalCg =
        dyn.allowFusedLocalAdvance && cfg.nv <= CompactWorldCgDofLimit && cfg.maxStorageBuffers >= FusedLocalAdvanceStorageBindings;
    cfg.islandCg = !cfg.hasArticulatedBodies && supportsCooperativeCg && wake.control && !model.sceneBodyMotion.empty() &&
                   smallMassBlocks && !preferDirectLocalCg && cfg.maxStorageBuffers >= CooperativeIslandStorageBindings;
    cfg.localCg = !cfg.hasArticulatedBodies &&
                  (cfg.islandCg || (supportsCooperativeCg && cfg.nv <= CompactWorldCgDofLimit && smallMassBlocks &&
                                    cfg.maxStorageBuffers >= LocalCgStorageBindings + packedLocalCg));
    cfg.compactSceneCg = cfg.localCg && wake.control;
    cfg.fuseLocalSceneSolveAndAdvance = !cfg.islandCg && cfg.localCg && cfg.compactSceneCg && dyn.allowFusedLocalAdvance &&
                                        cfg.maxStorageBuffers >= FusedLocalAdvanceStorageBindings;
    cfg.tiledIslandPlan = cfg.islandCg && (cfg.islandBlocks > LocalIslandPlanBlocks || cfg.nv > LocalCgDofLimit);
    cfg.largeIslandDofs = cfg.islandCg ? cfg.nv : 0;
    cfg.needsGlobalCgScratch = !cfg.fuseLocalSceneSolveAndAdvance;
    return cfg;
}

void AppendContactRowBuilder(StepBuilder &b, const InxPhyGpuModel &model, const ContactSlots &stream,
                             const ContactDynamics &dyn, const SceneWakeWork &wake, uint32_t sceneJoints,
                             ConstraintSolverConfig &cfg)
{
    const auto across = [count = b.worlds](uint64_t words) { return words * count; };
    const uint64_t globalIslandCounters = (cfg.tiledIslandPlan ? 3ull * cfg.islandBlocks : 0) + cfg.largeIslandDofs;
    cfg.remainingIslands =
        cfg.islandCg ? b.Zero("contactIslandCounts", b.worlds + 3ull + across(globalIslandCounters)) : NoModelIndex;
    cfg.islandDispatch = cfg.islandCg ? b.Slot(12, BufferUsageFlags::Indirect) : NoModelIndex;

    if (cfg.detectContacts && (!cfg.singleTileContactRows || !cfg.compactContactWake)) {
        const auto phases = ContactMergeWork + cfg.mergeLevels + cfg.tiledContactRows;
        cfg.contactWork = {b.Slot(uint64_t{phases} * (uint64_t{b.worlds} + 1)),
                           b.Slot(4 * uint64_t{phases}, BufferUsageFlags::Indirect)};
        std::vector<Use> plan{{0, cfg.settings, R},
                              {2, stream.counts, R},
                              {44, cfg.contactWork.offsets, W, true},
                              {43, cfg.contactWork.grids, W, true}};
        if (cfg.islandCg)
            plan.insert(plan.end(), {{40, cfg.remainingIslands, W}, {41, cfg.islandDispatch, W, true}});
        const auto *entry = cfg.islandCg ? "plan_scene_island_contact_work" : "plan_contact_work";
        b.dispatches.push_back(b.Bind("contact_constraints", entry, phases, plan, true));
        b.dispatches.back().groupCountY = 1;
    } else if (cfg.detectContacts && cfg.islandCg) {
        const std::array<Use, 3> reset{{{0, cfg.settings, R}, {40, cfg.remainingIslands, W}, {41, cfg.islandDispatch, W, true}}};
        b.dispatches.push_back(b.Bind("contact_constraints", "reset_contact_island_work", 1, reset, true));
        b.dispatches.back().groupCountY = 1;
    }
    if (wake.control)
        AddSceneWakeWork(b, model, dyn, wake, cfg.detectContacts ? &stream : nullptr, cfg.contactWork, cfg.settings,
                         cfg.contactTopology, sceneJoints, cfg.compactContactWake);

    cfg.counters =
        cfg.detectContacts && wake.control ? b.AdmittedScratch("constraintCounts", across(2)) : b.Slot(across(2));
    cfg.rowStore = b.Zero("constraintRows", across(12 * uint64_t{cfg.rows}));
    cfg.jointRows = b.sceneJointState != NoModelIndex
        ? b.Zero("sceneJointRowCapture", across(4 * (1 + 2 * 12) * uint64_t{b.sceneJointCount})) : NoModelIndex;
    cfg.columnStore = b.Zero("constraintColumns", across(2 * uint64_t{cfg.columns}));
    cfg.transposeAddress =
        cfg.localCg ? NoModelIndex : b.Zero("constraintTransposeAddress", across(2 * uint64_t{cfg.nv} + 1));
    cfg.transposeEntries = b.Zero("constraintTransposeEntries", across(2 * uint64_t{cfg.columns}));
    cfg.constraintState = b.Zero("constraintSolveState", across(6 * uint64_t{cfg.rows}));
    cfg.acceleration = cfg.fuseLocalSceneSolveAndAdvance ? NoModelIndex : b.Zero("contactAcceleration", across(cfg.nv));

    if (!cfg.detectContacts) {
        std::vector<Use> reset{{0, cfg.settings, R}, {5, cfg.counters, W, true}};
        if (cfg.islandCg)
            reset.insert(reset.end(), {{40, cfg.remainingIslands, W}, {41, cfg.islandDispatch, W, true}});
        const auto *entry = cfg.islandCg ? "reset_island_constraint_rows" : "reset_constraint_rows";
        auto dispatch = b.Bind("contact_constraints", entry, b.worlds, reset);
        dispatch.groupCountY = 1;
        LinearGrid(dispatch);
        b.dispatches.push_back(std::move(dispatch));
        return;
    }

    cfg.reservations = b.Zero("contactReservations", across(4 * uint64_t{cfg.contacts}));
    auto order = NoModelIndex;
    const bool filterActiveSceneContacts =
        cfg.tiledContactRows && wake.control && cfg.mergeLevels != 0 && cfg.maxStorageBuffers >= 12u;
    const auto activeCounts = filterActiveSceneContacts ? b.Zero("activeContactCounts", b.worlds) : stream.counts;
    if (filterActiveSceneContacts) {
        b.Add("contact_constraints", "reset_active_contact_counts", b.worlds,
              {{0, cfg.settings, R}, {46, activeCounts, W, true}});
        b.dispatches.back().groupCountY = 1;
        b.Add("contact_constraints", "filter_active_scene_contacts", 1,
              {{0, cfg.settings, R},
               {1, stream.records, R},
               {2, stream.counts, R},
               {3, cfg.contactTopology, R},
               {4, dyn.dofs, R},
               {6, cfg.reservations, W},
               {20, order = b.Zero("contactOrder", across(uint64_t{cfg.contacts} * 2ull)), W},
               {25, wake.control->activity, R},
               {44, cfg.contactWork.offsets, R},
               {46, activeCounts, RW}});
        SetContactWorkGrid(b.dispatches.back(), cfg.contactWork, ContactWakeWork);
        const auto phases = ContactMergeWork + cfg.mergeLevels + cfg.tiledContactRows;
        const std::array<Use, 4> filteredPlan{
            {{0, cfg.settings, R}, {2, activeCounts, R}, {44, cfg.contactWork.offsets, RW}, {43, cfg.contactWork.grids, RW}}};
        b.dispatches.push_back(
            b.Bind("contact_constraints", "plan_filtered_contact_work", phases, filteredPlan, true));
        b.dispatches.back().groupCountY = 1;
    }
    if (!cfg.singleTileContactRows) {
        if (order == NoModelIndex)
            order = b.Zero("contactOrder", across(uint64_t{cfg.contacts} * (cfg.mergeLevels != 0 ? 2 : 1)));
        b.Add("contact_constraints",
              filterActiveSceneContacts ? "sort_filtered_contact_tiles" : "sort_contact_tiles", 1,
              {{0, cfg.settings, R},
               {1, stream.records, R},
               {2, activeCounts, R},
               {20, order, filterActiveSceneContacts ? RW : W},
               {44, cfg.contactWork.offsets, R}});
        SetContactWorkGrid(b.dispatches.back(), cfg.contactWork, ContactSortWork);
        for (uint32_t level = 0; level < cfg.mergeLevels; ++level) {
            const auto merge = b.Seed("contactMerge" + std::to_string(level), 1, &level);
            b.Add("contact_constraints", "merge_contact_tiles", 1,
                  {{0, cfg.settings, R},
                   {1, stream.records, R},
                   {2, activeCounts, R},
                   {20, order, RW},
                   {22, merge, R},
                   {44, cfg.contactWork.offsets, R}});
            SetContactWorkGrid(b.dispatches.back(), cfg.contactWork, ContactMergeWork + level);
        }
    }
    const std::array<Use, 5> output{{{7, cfg.rowStore, W},
                                     {8, cfg.columnStore, W},
                                     {9, dyn.centeredDof, R},
                                     {10, dyn.subtreeCom, R},
                                     {11, dyn.velocities, R}}};
    if (cfg.tiledContactRows) {
        const auto *measureEntry = wake.control ? "measure_scene_contact_tiles" : "measure_contact_tiles";
        const auto tileWidth = b.Resolve("contact_constraints", measureEntry).second.workgroupSize[0];
        const auto prefixes = b.Zero("contactRowPrefixes", across(2ull * ((cfg.contacts - 1) / tileWidth + 1)));
        const std::vector<Use> common{
            {0, cfg.settings, R}, {1, stream.records, R}, {2, activeCounts, R},        {3, cfg.contactTopology, R},
            {4, dyn.dofs, R},     {20, order, R},         {44, cfg.contactWork.offsets, R}};
        auto measure = common;
        measure.insert(measure.end(), {{6, cfg.reservations, filterActiveSceneContacts ? RW : W}, {45, prefixes, W}});
        if (wake.control)
            measure.push_back({25, wake.control->activity, R});
        b.dispatches.push_back(b.Bind("contact_constraints", measureEntry, 1, measure));
        SetContactWorkGrid(b.dispatches.back(), cfg.contactWork, cfg.rowPhase);
        const std::array<Use, 4> scan{
            {{0, cfg.settings, R}, {5, cfg.counters, W, true}, {44, cfg.contactWork.offsets, R}, {45, prefixes, RW}}};
        b.dispatches.push_back(b.Bind("contact_constraints", "scan_contact_tiles", 1, scan, true));
        auto build = common;
        build.insert(build.end(), {{6, cfg.reservations, RW}, {45, prefixes, R}});
        build.insert(build.end(), output.begin(), output.end());
        if (cfg.buildWithPrescribedMotion)
            build.insert(build.end(), {{18, dyn.prescribedMotion, R}, {19, dyn.fixedSteps, R}});
        const auto *entry =
            cfg.buildWithPrescribedMotion ? "build_tiled_controlled_contact_rows" : "build_tiled_contact_rows";
        b.dispatches.push_back(b.Bind("contact_constraints", entry, 1, build));
        SetContactWorkGrid(b.dispatches.back(), cfg.contactWork, cfg.rowPhase);
        return;
    }

    constexpr uint32_t FusedContactRowBindings = 20;
    const bool fuseLocalRows =
        cfg.compactContactWake && cfg.buildWithPrescribedMotion && cfg.maxStorageBuffers >= FusedContactRowBindings;
    const bool needsRowDispatch = !fuseLocalRows || !cfg.singleTileContactRows;
    const auto *buildEntry = cfg.buildWithPrescribedMotion ? "build_controlled_contact_rows" : "build_contact_rows";
    auto rowTiles = NoModelIndex;
    std::vector<Use> reserve{{0, cfg.settings, R},        {1, stream.records, R}, {2, stream.counts, R},
                             {3, cfg.contactTopology, R}, {4, dyn.dofs, R},       {5, cfg.counters, W, true},
                             {6, cfg.reservations, W}};
    if (needsRowDispatch) {
        const auto rowGroupSize = b.Resolve("contact_constraints", buildEntry).second.workgroupSize[0];
        rowTiles = b.Zero("contactRowTiles", across((cfg.contacts - 1) / rowGroupSize + 1));
        reserve.insert(reserve.end(),
                       {{26, stream.rowGrid, RW}, {27, stream.rowTileCount, RW}, {28, rowTiles, W}});
    }
    if (fuseLocalRows) {
        reserve.insert(reserve.end(), output.begin(), output.end());
        reserve.insert(reserve.end(), {{18, dyn.prescribedMotion, R}, {19, dyn.fixedSteps, R}});
    }
    if (order != NoModelIndex)
        reserve.push_back({20, order, R});
    if (wake.control) {
        reserve.push_back({25, wake.control->activity, R});
        const auto *entry =
            fuseLocalRows
                ? (cfg.singleTileContactRows ? "make_compact_scene_contact_rows" : "make_scene_contact_rows")
                : (cfg.singleTileContactRows ? "reserve_compact_scene_contact_rows" : "reserve_scene_contact_rows");
        b.dispatches.push_back(b.BindAdmitted("contact_constraints", entry, 1, reserve));
    } else {
        b.dispatches.push_back(b.Bind("contact_constraints", "reserve_contact_rows", 1, reserve));
    }
    if (needsRowDispatch) {
        std::vector<Use> buildRows{
            {0, cfg.settings, R}, {1, stream.records, R}, {2, stream.counts, R},        {3, cfg.contactTopology, R},
            {4, dyn.dofs, R},     {6, cfg.reservations, R}, {27, stream.rowTileCount, R}, {28, rowTiles, R}};
        buildRows.insert(buildRows.end(), output.begin(), output.end());
        if (cfg.buildWithPrescribedMotion)
            buildRows.insert(buildRows.end(), {{18, dyn.prescribedMotion, R}, {19, dyn.fixedSteps, R}});
        auto contactRows = b.Bind("contact_constraints", buildEntry, 1, buildRows);
        contactRows.groupCountY = 1;
        contactRows.indirectArguments = ComputeWorkRange{stream.rowGrid, 0, ComputeIndirectArguments::ByteSize};
        b.dispatches.push_back(std::move(contactRows));
    }
}

void AppendJointAndAxisLockRows(StepBuilder &b, const InxPhyGpuModel &model, const ContactDynamics &dyn,
                              const SceneWakeWork &wake, uint32_t sceneJoints, uint32_t jointParameters,
                              const ConstraintSolverConfig &cfg)
{
    if (!model.jointConstraints.empty() && dyn.positions != NoModelIndex && dyn.joints != NoModelIndex) {
        const auto candidateCount = static_cast<uint32_t>(model.jointConstraints.size());
        const ModelWords jcDims{candidateCount, model.dimensions.state[0], 0u, 0u};
        const auto dimsSlot = b.Seed("jointConstraintDimensions", 4, &jcDims);
        const auto jcSlot = b.BindWorldTable("jointConstraints", model, &InxPhyGpuModel::jointConstraints);
        const auto dummyEq = b.Zero("jointEqualityActive", 1);
        b.Add("joint_constraints", "emit_joint_constraint_rows", candidateCount,
              {{0, cfg.settings, R},
               {1, dimsSlot, R},
               {2, jcSlot, R},
               {3, dyn.joints, R},
               {4, dummyEq, R},
               {5, cfg.counters, RW},
               {7, cfg.rowStore, W},
               {8, cfg.columnStore, W},
               {9, dyn.positions, R},
               {10, dyn.velocities, R}});
    }

    if (!model.sceneJoints.empty()) {
        const auto jointCount = model.sceneJoints[0][0];
        const auto sixCount = model.sceneJoints[0][2];
        if (dyn.prescribedMotion != NoModelIndex)
            b.AddAdmitted("spatial_constraints", "write_scene_prescribed_velocities", cfg.nb,
                          {{4, dyn.subtreeCom, R},
                           {12, dyn.bodyModel, R},
                           {13, dyn.prescribedMotion, R},
                           {14, dyn.fixedSteps, R},
                           {15, dyn.bodyVelocity, W},
                           {16, dyn.motionModel, R}});
        const auto addJoints = [&](std::string_view entry, uint32_t count) {
            if (count == 0)
                return;
            std::vector<Use> bindings{
                {0, cfg.settings, R},     {1, sceneJoints, R},     {3, dyn.bodyPose, R},
                {4, dyn.subtreeCom, R},   {5, cfg.counters, RW},   {6, dyn.centeredDof, R},
                {7, cfg.rowStore, W},     {8, cfg.columnStore, W}, {10, dyn.bodyVelocity, R},
                {11, dyn.velocities, R},  {17, jointParameters, R}};
            if (wake.control)
                bindings.insert(bindings.end(), {{12, dyn.bodyModel, R}, {18, wake.control->activity, R}});
            if (b.sceneJointState != NoModelIndex)
                bindings.insert(bindings.end(), {{50, b.sceneJointState, R}, {51, cfg.jointRows, W}});
            b.dispatches.push_back(wake.control ? b.BindAdmitted("spatial_constraints", entry, count, bindings)
                                                : b.Bind("spatial_constraints", entry, count, bindings));
        };
        addJoints(b.sceneJointState != NoModelIndex ? "emit_watched_scene_joint_rows" :
                  (wake.control ? "emit_controlled_scene_joint_rows" : "emit_scene_joint_rows"), jointCount - sixCount);
        addJoints(b.sceneJointState != NoModelIndex ? "emit_watched_scene_six_dof_rows" :
                  (wake.control ? "emit_controlled_scene_six_dof_rows" : "emit_scene_six_dof_rows"), sixCount);
    }
    if (!cfg.lockedBodies.empty()) {
        const auto bodyRows = b.Shared("sceneLockedBodies", cfg.lockedBodies);
        std::vector<Use> bindings{{0, cfg.settings, R},       {3, dyn.bodyPose, R},   {5, cfg.counters, RW},
                                  {6, dyn.centeredDof, R},    {7, cfg.rowStore, W},   {8, cfg.columnStore, W},
                                  {10, dyn.bodyVelocity, R},  {12, dyn.bodyModel, R}, {22, bodyRows, R}};
        if (wake.control)
            bindings.push_back({18, wake.control->activity, R});
        const auto *entry = wake.control ? "emit_controlled_scene_axis_locks" : "emit_scene_axis_locks";
        const auto count = static_cast<uint32_t>(cfg.lockedBodies.size());
        b.dispatches.push_back(wake.control ? b.BindAdmitted("spatial_constraints", entry, count, bindings)
                                            : b.Bind("spatial_constraints", entry, count, bindings));
    }
}

void AppendIslandCgSolver(StepBuilder &b, const ContactSlots &stream, const InxPhyGpuContactSolver &solver,
                          const ContactDynamics &dyn, const SceneWakeWork &wake, const ConstraintSolverConfig &cfg)
{
    const bool hasSuperIslands = cfg.tiledIslandPlan && cfg.islandBlocks > SuperIslandMaxLocalBlocks;
    uint32_t superHeader = NoModelIndex;
    uint32_t superState = NoModelIndex;
    uint32_t superPartials = NoModelIndex;
    uint32_t superDispatches = NoModelIndex;
    uint32_t superDotDispatch = NoModelIndex;
    uint32_t superResetDispatch = NoModelIndex;
    uint32_t superSearchDispatch = NoModelIndex;
    if (hasSuperIslands) {
        constexpr uint32_t minSuperBlocks = SuperIslandMaxLocalBlocks + 1;
        const uint64_t maxSuperPerWorld = cfg.islandBlocks / minSuperBlocks + 1;
        const uint64_t maxSuperTotal = uint64_t{b.worlds} * maxSuperPerWorld;
        const uint64_t maxDofTilesPerWorld = (cfg.islandBlocks + 31ull) / 32ull + maxSuperPerWorld;
        const uint64_t maxRowTilesPerWorld = (cfg.rows + 255ull) / 256ull + maxSuperPerWorld;
        const uint64_t partialFloat4s =
            uint64_t{b.worlds} * maxDofTilesPerWorld + 4ull * uint64_t{b.worlds} * maxRowTilesPerWorld;
        superHeader = b.Slot(8);
        superState = b.Zero("contactSuperIslandState", 4ull * 11ull * maxSuperTotal);
        superPartials = b.Zero("contactSuperIslandPartials", 4ull * partialFloat4s);
        superDispatches = b.Slot(4 * 7, BufferUsageFlags::Indirect);
        superDotDispatch = b.Slot(4, BufferUsageFlags::Indirect);
        superResetDispatch = b.Slot(4, BufferUsageFlags::Indirect);
        superSearchDispatch = b.Slot(4, BufferUsageFlags::Indirect);
        const std::array<Use, 5> resetUses{{{46, superHeader, W, true},
                                            {49, superDispatches, W, true},
                                            {42, superDotDispatch, W, true},
                                            {44, superResetDispatch, W, true},
                                            {45, superSearchDispatch, W, true}}};
        auto resetSuper = b.Bind("contact_cg", "reset_super_island_work", 1, resetUses, true);
        resetSuper.groupCountY = 1;
        b.dispatches.push_back(std::move(resetSuper));
    }
    if (cfg.tiledIslandPlan) {
        const auto plan = [&](std::string_view entry, uint32_t extent, std::vector<Use> work) {
            std::vector<Use> bindings{{0, cfg.settings, R}, {1, cfg.opt, R}, {2, cfg.counters, R}, {33, cfg.islandWork, RW}};
            bindings.insert(bindings.end(), work.begin(), work.end());
            b.dispatches.push_back(b.BindSelected("contact_cg", entry, extent, std::move(bindings)));
        };
        plan("reset_large_scene_island_counts", cfg.islandBlocks,
             {{11, cfg.massTopology, R}, {34, cfg.remainingIslands, W}, {35, dyn.bodyModel, R}, {36, wake.groups, R}});
        plan("count_large_scene_island_members", cfg.islandBlocks,
             {{3, cfg.rowStore, R}, {4, cfg.columnStore, R}, {34, cfg.remainingIslands, RW}});
        plan("scan_large_scene_island_tiles", cfg.islandBlocks, {{34, cfg.remainingIslands, RW}});
        plan("allocate_large_scene_island_ranges", 1, {{34, cfg.remainingIslands, RW}, {41, cfg.islandDispatch, RW}});
        std::vector<Use> scatterUses{{3, cfg.rowStore, R},       {4, cfg.columnStore, R},
                                     {8, cfg.acceleration, W},   {34, cfg.remainingIslands, RW},
                                     {38, dyn.warmstart, R},     {39, dyn.smoothAcceleration, R}};
        if (hasSuperIslands)
            scatterUses.insert(scatterUses.end(),
                               {{46, superHeader, RW}, {47, superState, RW}, {49, superDispatches, RW}});
        plan(hasSuperIslands ? "scatter_super_scene_islands" : "scatter_large_scene_islands", cfg.islandBlocks,
             std::move(scatterUses));
    } else {
        b.dispatches.push_back(b.BindSelected("contact_cg", "plan_scene_contact_islands", 1,
                                              {{0, cfg.settings, R},
                                               {1, cfg.opt, R},
                                               {2, cfg.counters, R},
                                               {3, cfg.rowStore, R},
                                               {4, cfg.columnStore, R},
                                               {8, cfg.acceleration, W},
                                               {11, cfg.massTopology, R},
                                               {33, cfg.islandWork, RW},
                                               {34, cfg.remainingIslands, RW},
                                               {35, dyn.bodyModel, R},
                                               {36, wake.groups, R},
                                               {38, dyn.warmstart, R},
                                               {39, dyn.smoothAcceleration, R},
                                               {41, cfg.islandDispatch, RW}}));
    }
    std::vector<Use> solve{{0, cfg.settings, R},           {1, cfg.opt, R},
                           {3, cfg.rowStore, R},           {4, cfg.columnStore, R},
                           {5, stream.records, R},         {6, cfg.constraintState, RW},
                           {8, cfg.acceleration, RW},      {9, dyn.smoothForce, R},
                           {10, dyn.mass, R},
                           {34, cfg.remainingIslands, RW}, {39, dyn.smoothAcceleration, R},
                           {33, cfg.islandWork, R}};
    solve.push_back({11, cfg.massTopology, R});
    auto packed = b.Bind("contact_cg", "cg_solve_packed_scene_islands", 1, solve);
    packed.indirectArguments = ComputeWorkRange{cfg.islandDispatch, 0, ComputeIndirectArguments::ByteSize};
    b.dispatches.push_back(std::move(packed));
    solve.pop_back();
    solve.back().access = RW;
    solve.insert(solve.end(),
                 {{15, cfg.history, RW}, {17, cfg.products, RW}, {19, cfg.hessianFactors, RW}, {24, cfg.transposeEntries, RW}});
    auto smallCoop = b.Bind("contact_cg", "cg_solve_scene_islands", 1, solve);
    smallCoop.indirectArguments =
        ComputeWorkRange{cfg.islandDispatch, sizeof(ModelWords), ComputeIndirectArguments::ByteSize};
    b.dispatches.push_back(std::move(smallCoop));
    auto largeCoop = b.Bind("contact_cg", "cg_solve_large_scene_islands", 1, std::move(solve));
    largeCoop.indirectArguments =
        ComputeWorkRange{cfg.islandDispatch, 2 * sizeof(ModelWords), ComputeIndirectArguments::ByteSize};
    b.dispatches.push_back(std::move(largeCoop));

    if (!hasSuperIslands)
        return;

    const auto addSuper = [&](std::string_view entry, uint32_t gridSlot, std::vector<Use> uses) {
        auto dispatch = b.Bind("contact_cg", entry, 1, std::move(uses), true);
        dispatch.groupCountY = 1;
        dispatch.indirectArguments = ComputeWorkRange{superDispatches, uint64_t{gridSlot} * sizeof(ModelWords),
                                                      ComputeIndirectArguments::ByteSize};
        b.dispatches.push_back(std::move(dispatch));
    };
    const auto addSuperCtrl = [&](std::string_view entry, uint32_t ctrlBuffer, std::vector<Use> uses) {
        auto dispatch = b.Bind("contact_cg", entry, 1, std::move(uses), true);
        dispatch.groupCountY = 1;
        dispatch.indirectArguments = ComputeWorkRange{ctrlBuffer, 0, ComputeIndirectArguments::ByteSize};
        b.dispatches.push_back(std::move(dispatch));
    };

    addSuper("super_sort_tiles", 5,
             {{0, cfg.settings, R}, {1, cfg.opt, R}, {33, cfg.islandWork, RW}, {46, superHeader, R}, {47, superState, R}});
    const uint32_t maxSuperSortItems = std::max(cfg.islandBlocks, cfg.rows);
    for (uint32_t mergeLevel = 0; (256ull << mergeLevel) < maxSuperSortItems; ++mergeLevel) {
        const auto mergeSeed = b.Seed("superMerge" + std::to_string(mergeLevel), 1, &mergeLevel);
        addSuper("super_merge_islands", 5,
                 {{0, cfg.settings, R},
                  {1, cfg.opt, R},
                  {33, cfg.islandWork, RW},
                  {43, mergeSeed, R},
                  {46, superHeader, R},
                  {47, superState, R}});
    }
    addSuper("super_zero_cursors", 1,
             {{0, cfg.settings, R},
              {1, cfg.opt, R},
              {8, cfg.acceleration, R},
              {9, dyn.smoothForce, R},
              {10, dyn.mass, R},
              {15, cfg.history, W},
              {17, cfg.products, RW},
              {33, cfg.islandWork, RW},
              {34, cfg.remainingIslands, RW},
              {39, dyn.smoothAcceleration, R},
              {46, superHeader, R},
              {47, superState, R},
              {48, superPartials, RW}});
    addSuper("super_count_and_init_rows", 4,
             {{0, cfg.settings, R},
              {1, cfg.opt, R},
              {3, cfg.rowStore, R},
              {4, cfg.columnStore, R},
              {5, stream.records, R},
              {6, cfg.constraintState, RW},
              {8, cfg.acceleration, R},
              {15, cfg.history, R},
              {33, cfg.islandWork, R},
              {34, cfg.remainingIslands, RW},
              {46, superHeader, R},
              {47, superState, R},
              {48, superPartials, W}});
    addSuper("super_scan_transpose_tiles", 1,
             {{0, cfg.settings, R},
              {1, cfg.opt, R},
              {33, cfg.islandWork, RW},
              {34, cfg.remainingIslands, RW},
              {46, superHeader, R},
              {47, superState, R},
              {48, superPartials, RW}});
    addSuper("super_finalize_transpose_prefix", 2,
             {{0, cfg.settings, R},
              {1, cfg.opt, R},
              {42, superDotDispatch, W},
              {44, superResetDispatch, RW},
              {45, superSearchDispatch, W},
              {46, superHeader, RW},
              {47, superState, RW},
              {48, superPartials, RW}});
    addSuper("super_scatter_transpose", 4,
             {{0, cfg.settings, R},
              {1, cfg.opt, R},
              {3, cfg.rowStore, R},
              {4, cfg.columnStore, R},
              {24, cfg.transposeEntries, RW},
              {33, cfg.islandWork, R},
              {34, cfg.remainingIslands, RW},
              {46, superHeader, R},
              {47, superState, R},
              {48, superPartials, R}});
    addSuperCtrl("super_reset_warmstart", superResetDispatch,
                 {{0, cfg.settings, R},
                  {1, cfg.opt, R},
                  {3, cfg.rowStore, R},
                  {4, cfg.columnStore, R},
                  {5, stream.records, R},
                  {6, cfg.constraintState, RW},
                  {8, cfg.acceleration, RW},
                  {10, dyn.mass, R},
                  {17, cfg.products, RW},
                  {33, cfg.islandWork, R},
                  {39, dyn.smoothAcceleration, R},
                  {46, superHeader, R},
                  {47, superState, R}});

    const uint32_t lineRounds = std::min<uint32_t>(2u, solver.lineIterations);
    const uint32_t superIterations = solver.iterations;
    constexpr uint32_t hessianRefreshIterations = UINT32_MAX;
    for (uint32_t iteration = 0; iteration <= superIterations; ++iteration) {
        const bool first = iteration == 0;
        const bool refactor = iteration < hessianRefreshIterations;
        const bool persistFactor = refactor && (iteration + 1 == hessianRefreshIterations) &&
                                   (iteration < superIterations);
        std::vector<Use> superGradUses{{0, cfg.settings, R},
                                       {1, cfg.opt, R},
                                       {6, cfg.constraintState, R},
                                       {9, dyn.smoothForce, R},
                                       {15, cfg.history, R},
                                       {17, cfg.products, R},
                                       {24, cfg.transposeEntries, first ? RW : R},
                                       {33, cfg.islandWork, RW},
                                       {46, superHeader, R},
                                       {47, superState, R},
                                       {48, superPartials, RW}};
        if (!refactor || persistFactor)
            superGradUses.push_back({19, cfg.hessianFactors, persistFactor ? W : R});
        if (refactor)
            superGradUses.push_back({10, dyn.mass, R});
        const char *gradEntry = first           ? "super_fused_first_grad_precond_dot"
                                : persistFactor ? "super_persist_refactor_grad_precond_dot"
                                : refactor      ? "super_refactor_grad_precond_dot"
                                                : "super_fused_grad_precond_dot";
        addSuper(gradEntry, 3, std::move(superGradUses));
        addSuperCtrl("super_finalize_dot", superDotDispatch,
                     {{0, cfg.settings, R},
                      {1, cfg.opt, R},
                      {34, cfg.remainingIslands, RW},
                      {45, superSearchDispatch, RW},
                      {46, superHeader, RW},
                      {47, superState, RW},
                      {48, superPartials, R},
                      {49, superDispatches, RW}});
        if (iteration == superIterations)
            break;
        addSuper("super_update_dir_and_mass_ray", 3,
                 {{0, cfg.settings, R},
                  {1, cfg.opt, R},
                  {9, dyn.smoothForce, R},
                  {10, dyn.mass, R},
                  {15, cfg.history, RW},
                  {17, cfg.products, RW},
                  {33, cfg.islandWork, R},
                  {46, superHeader, R},
                  {47, superState, R},
                  {48, superPartials, RW}});
        addSuper("super_write_ray_and_eval_origin", 4,
                 {{0, cfg.settings, R},
                  {1, cfg.opt, R},
                  {3, cfg.rowStore, R},
                  {4, cfg.columnStore, R},
                  {5, stream.records, R},
                  {6, cfg.constraintState, RW},
                  {15, cfg.history, R},
                  {33, cfg.islandWork, R},
                  {46, superHeader, R},
                  {47, superState, R},
                  {48, superPartials, RW}});
        addSuperCtrl("super_begin_line_search", superSearchDispatch,
                     {{0, cfg.settings, R},
                      {1, cfg.opt, R},
                      {46, superHeader, RW},
                      {47, superState, RW},
                      {48, superPartials, R},
                      {49, superDispatches, RW}});
        for (uint32_t r = 0; r < lineRounds; ++r) {
            addSuper("super_eval_ray_quad", 6,
                     {{0, cfg.settings, R},
                      {1, cfg.opt, R},
                      {3, cfg.rowStore, R},
                      {5, stream.records, R},
                      {6, cfg.constraintState, R},
                      {33, cfg.islandWork, R},
                      {46, superHeader, R},
                      {47, superState, R},
                      {48, superPartials, RW}});
            addSuperCtrl("super_step_ray_quad", superSearchDispatch,
                         {{0, cfg.settings, R},
                          {1, cfg.opt, R},
                          {46, superHeader, RW},
                          {47, superState, RW},
                          {48, superPartials, R},
                          {49, superDispatches, RW}});
        }
        addSuper("super_apply_step", 5,
                 {{0, cfg.settings, R},
                  {1, cfg.opt, R},
                  {3, cfg.rowStore, R},
                  {5, stream.records, R},
                  {6, cfg.constraintState, RW},
                  {8, cfg.acceleration, RW},
                  {15, cfg.history, R},
                  {17, cfg.products, RW},
                  {33, cfg.islandWork, R},
                  {46, superHeader, R},
                  {47, superState, RW}});
    }
}

void AppendGlobalAndLocalCgSolver(StepBuilder &b, const InxPhyGpuModel &model, const ContactSlots &stream,
                                  const InxPhyGpuContactSolver &solver, const ContactDynamics &dyn,
                                  uint32_t factors, bool contactReports, const SceneWakeWork &wake,
                                  const ConstraintSolverConfig &cfg)
{
    if (cfg.fuseLocalSceneSolveAndAdvance) {
        const bool dampedAdvance = dyn.sceneMotion != NoModelIndex;
        const bool bodySramArticulated = dampedAdvance && cfg.islandBlocks > 0 && cfg.islandBlocks <= 16 &&
                                         cfg.nv == cfg.islandBlocks * 6 && model.dimensions.layout[3] == cfg.islandBlocks * 21;
        std::vector<Use> bindings{{0, cfg.settings, R},
                                  {1, cfg.opt, R},
                                  {2, cfg.counters, R},
                                  {3, cfg.rowStore, R},
                                  {4, cfg.columnStore, R},
                                  {5, stream.records, R},
                                  {6, cfg.constraintState, RW},
                                  {9, dyn.smoothForce, R},
                                  {10, dyn.mass, R},
                                  {24, cfg.transposeEntries, RW},
                                  {25, stream.candidateCounts, R},
                                  {26, stream.counts, R},
                                  {27, cfg.status, RW, !wake.control && !contactReports},
                                  {30, stream.narrowphaseStatus, R},
                                  {39, dyn.smoothAcceleration, R},
                                  {50, dyn.motionModel, R},
                                  {51, dyn.dofs, R},
                                  {52, wake.control->activity, R},
                                  {53, dyn.stepSizes, R},
                                  {54, dyn.velocities, RW},
                                  {55, dyn.positions, RW},
                                  {56, dyn.joints, R},
                                  {57, dyn.warmstart, RW}};
        if (!bodySramArticulated)
            bindings.push_back({11, cfg.massTopology, R});
        if (dampedAdvance) {
            bindings.push_back({35, dyn.bodyModel, R});
            bindings.push_back({58, dyn.sceneMotion, R});
        }
        const auto *fusedEntry =
            dampedAdvance ? (bodySramArticulated ? (b.sceneJointState != NoModelIndex
                                                     ? "cg_seed_solve_and_advance_watched_articulated_scene"
                                                     : "cg_seed_solve_and_advance_damped_articulated_scene")
                                                 : "cg_seed_solve_and_advance_damped_local_scene")
                          : "cg_seed_solve_and_advance_local_scene";
        b.dispatches.push_back(b.BindSelected("contact_cg", fusedEntry, 1, std::move(bindings), true));
        return;
    }

    if (cfg.localCg) {
        const auto *entry = cfg.compactSceneCg ? "cg_solve_local_scene_blocks" : "cg_solve_local_blocks";
        const std::initializer_list<Use> bindings{
            {0, cfg.settings, R},
            {1, cfg.opt, R},
            {2, cfg.counters, R},
            {3, cfg.rowStore, R},
            {4, cfg.columnStore, R},
            {5, stream.records, R},
            {6, cfg.constraintState, RW},
            {8, cfg.acceleration, RW},
            {9, dyn.smoothForce, R},
            {10, dyn.mass, R},
            {11, cfg.massTopology, R},
            {15, cfg.history, RW},
            {16, cfg.worldState, W, true},
            {17, cfg.products, RW},
            {cfg.compactSceneCg ? 19u : 18u, cfg.compactSceneCg ? cfg.hessianFactors : factors, cfg.compactSceneCg ? RW : R},
            {24, cfg.transposeEntries, RW},
            {39, dyn.smoothAcceleration, R}};
        b.dispatches.push_back(wake.control ? b.BindAdmitted("contact_cg", entry, 1, bindings)
                                            : b.Bind("contact_cg", entry, 1, bindings));
        return;
    }

    enum DispatchExtent : uint32_t
    {
        Worlds,
        Dofs,
        Rows,
        RowsOrDofs,
    };
    const auto grid = [indirectSlot = cfg.indirectSlot](uint32_t item) {
        return ComputeWorkRange{indirectSlot, uint64_t{item} * sizeof(ModelWords), ComputeIndirectArguments::ByteSize};
    };
    const auto bindActive = [&](std::string_view entry, uint32_t jobs, std::vector<Use> uses) {
        uses.push_back({PackedWorldBinding, cfg.activeWorlds, R});
        return b.Bind("contact_cg", entry, jobs, uses, false, true);
    };
    const auto addActive = [&](std::string_view entry, uint32_t jobs, std::vector<Use> uses, DispatchExtent extent) {
        auto dispatch = bindActive(entry, jobs, std::move(uses));
        dispatch.indirectArguments = grid(extent);
        b.dispatches.push_back(std::move(dispatch));
    };
    std::vector<Use> begin{{0, cfg.settings, R},  {1, cfg.opt, R},           {2, cfg.counters, R},
                           {10, dyn.mass, R},     {11, cfg.massTopology, R}, {16, cfg.worldState, W, true}};
    if (wake.control) {
        b.dispatches.push_back(b.BindSelected("contact_cg", "begin_contact_cg", 1, std::move(begin)));
    } else {
        begin.push_back({FixedWorldBinding, b.worldSelection, R});
        b.dispatches.push_back(b.Bind("contact_cg", "begin_contact_cg", 1, begin));
    }
    b.Add("contact_cg", "prepare_contact_solve_dispatches", 1,
          {{0, cfg.settings, R},
           {1, cfg.opt, R},
           {16, cfg.worldState, R},
           {28, cfg.indirectSlot, W, true},
           {29, cfg.directionIndirect, W, true},
           {32, cfg.activeWorlds, W},
           {FixedWorldBinding, b.worldSelection, R}});
    b.dispatches.back().groupCountY = 1;
    addActive(
        "count_cg_transpose", cfg.rows,
        {{0, cfg.settings, R}, {3, cfg.rowStore, R}, {4, cfg.columnStore, R}, {16, cfg.worldState, R}, {23, cfg.transposeAddress, RW}},
        Rows);
    addActive("prefix_cg_transpose", 1, {{0, cfg.settings, R}, {16, cfg.worldState, R}, {23, cfg.transposeAddress, RW}},
              Worlds);
    addActive("scatter_cg_transpose", cfg.rows,
              {{0, cfg.settings, R},
               {3, cfg.rowStore, R},
               {4, cfg.columnStore, R},
               {16, cfg.worldState, R},
               {23, cfg.transposeAddress, RW},
               {24, cfg.transposeEntries, W}},
              Rows);
    addActive("cg_initialize_constraint_residuals", cfg.rows,
              {{0, cfg.settings, R},
               {3, cfg.rowStore, R},
               {4, cfg.columnStore, R},
               {5, stream.records, R},
               {6, cfg.constraintState, W},
               {8, cfg.acceleration, R},
               {16, cfg.worldState, R}},
              Rows);
    addActive("cg_initial_mass_product", cfg.nv,
              {{0, cfg.settings, R},
               {1, cfg.opt, R},
               {8, cfg.acceleration, R},
               {10, dyn.mass, R},
               {11, cfg.massTopology, R},
               {16, cfg.worldState, R},
               {17, cfg.products, W}},
              Dofs);

    const bool fusedApply = cfg.maxStorageBuffers >= LineSearchApplyStorageBindings;
    std::optional<ComputeWorkDispatch> massSearch;
    ComputeWorkDispatch search;
    if (cfg.maxStorageBuffers >= FullSearchStorageBindings) {
        search = bindActive("cg_search_apply_step", 1,
                            {{0, cfg.settings, R},
                             {1, cfg.opt, R},
                             {3, cfg.rowStore, R},
                             {4, cfg.columnStore, R},
                             {5, stream.records, R},
                             {6, cfg.constraintState, RW},
                             {8, cfg.acceleration, RW},
                             {9, dyn.smoothForce, R},
                             {10, dyn.mass, R},
                             {11, cfg.massTopology, R},
                             {15, cfg.history, R},
                             {16, cfg.worldState, RW},
                             {17, cfg.products, RW}});
    } else {
        massSearch = bindActive("cg_ray_mass_and_gauss", 1,
                                {{0, cfg.settings, R},
                                 {1, cfg.opt, R},
                                 {9, dyn.smoothForce, R},
                                 {10, dyn.mass, R},
                                 {11, cfg.massTopology, R},
                                 {15, cfg.history, R},
                                 {16, cfg.worldState, RW},
                                 {17, cfg.products, RW}});
        massSearch->indirectArguments = grid(Worlds);
        std::vector<Use> uses{{0, cfg.settings, R},       {1, cfg.opt, R},
                              {3, cfg.rowStore, R},       {4, cfg.columnStore, R},
                              {5, stream.records, R},     {6, cfg.constraintState, RW},
                              {15, cfg.history, R},       {16, cfg.worldState, RW}};
        if (fusedApply) {
            uses.push_back({8, cfg.acceleration, RW});
            uses.push_back({17, cfg.products, RW});
        }
        search = bindActive(fusedApply ? "cg_line_search_apply_step" : "cg_line_search", 1, std::move(uses));
    }
    search.indirectArguments = grid(Worlds);

    for (uint32_t iteration = 0; iteration <= solver.iterations; ++iteration) {
        const bool first = iteration == 0;
        addActive(first ? "cg_project_first_gradient" : "cg_project_gradient", cfg.nv,
                  {{0, cfg.settings, R},
                   {6, cfg.constraintState, R},
                   {9, dyn.smoothForce, R},
                   {12, cfg.gradient, W},
                   {16, cfg.worldState, R},
                   {17, cfg.products, R},
                   {23, cfg.transposeAddress, R},
                   {24, cfg.transposeEntries, first ? RW : R}},
                  Dofs);
        b.dispatches.insert(b.dispatches.end(), cfg.precondition.begin(), cfg.precondition.end());
        auto direction = bindActive("cg_search_direction", 1,
                                    {{0, cfg.settings, R},
                                     {1, cfg.opt, R},
                                     {12, cfg.gradient, R},
                                     {13, cfg.preconditioned, R},
                                     {15, cfg.history, RW},
                                     {16, cfg.worldState, RW},
                                     {28, cfg.indirectSlot, RW}});
        direction.indirectArguments = ComputeWorkRange{cfg.directionIndirect, 0, ComputeIndirectArguments::ByteSize};
        b.dispatches.push_back(std::move(direction));
        if (iteration == solver.iterations)
            break;
        if (massSearch)
            b.dispatches.push_back(*massSearch);
        b.dispatches.push_back(search);
        if (!fusedApply) {
            addActive("cg_apply_step", std::max(cfg.nv, cfg.rows),
                      {{0, cfg.settings, R},
                       {3, cfg.rowStore, R},
                       {5, stream.records, R},
                       {6, cfg.constraintState, RW},
                       {8, cfg.acceleration, RW},
                       {15, cfg.history, R},
                       {16, cfg.worldState, R},
                       {17, cfg.products, RW}},
                      RowsOrDofs);
        }
    }
}

void AppendContactReportCapture(StepBuilder &b, const InxPhyGpuModel &model, const ContactSlots &stream,
                                const ContactDynamics &dyn, bool contactReports, uint32_t substeps,
                                SweptContactReports swept, const ConstraintSolverConfig &cfg,
                                ContactResponse &response)
{
    if (b.sceneJointState != NoModelIndex) {
        const ModelWords layout{b.sceneJointCount, cfg.rows, b.worlds, substeps};
        const auto config = b.Seed("sceneJointReactionLayout", 4, &layout, 1, BufferUsageFlags::Uniform);
        response.captureJointReactions = b.BindAdmitted("scene_joint_reactions", "capture_scene_joint_reactions", b.sceneJointCount,
            {{1, cfg.constraintState, R}, {2, cfg.status, R}, {3, dyn.fixedSteps, R}, {6, config, R},
             {50, b.sceneJointState, RW}, {51, cfg.jointRows, R},
             {53, b.sceneJointWatch, R}, {54, b.sceneJointReaction, RW}});
    }
    if (!contactReports || !cfg.detectContacts)
        return;

    const auto across = [count = b.worlds](uint64_t words) { return words * count; };
    const bool multiple = substeps > 1;
    const auto reportCapacity = uint64_t{cfg.contacts} + swept.capacity;
    const auto output =
        b.Zero("contactReports", across(24 * reportCapacity * substeps), BufferUsageFlags::TransferSource);
    const uint32_t filterWordsPerWorld = std::max(1u, (model.dimensions.layout[0] + 15u) / 16u);
    const std::vector<uint32_t> defaultFilter(filterWordsPerWorld, 0xFFFFFFFFu);
    const auto filter = b.Seed("contactReportFilter", filterWordsPerWorld, defaultFilter.data(), b.worlds);
    const auto inlineOutput =
        b.Zero("inlineContactReports", 24ull * InlineContactReportCapacity, BufferUsageFlags::TransferSource);
    response.reportRecords = output;
    response.reportCapacity = static_cast<uint32_t>(reportCapacity);
    response.reportFilter = filter;
    response.inlineReportRecords = inlineOutput;
    response.reportFilterWordsPerWorld = filterWordsPerWorld;
    const bool prescribed = dyn.prescribedMotion != NoModelIndex;
    std::vector<Use> uses{
        {0, cfg.settings, R},        {1, stream.records, R},    {2, stream.counts, R},       {3, cfg.contactTopology, R},
        {4, cfg.reservations, R},    {5, cfg.constraintState, R}, {6, dyn.bodyVelocity, R},  {7, dyn.subtreeCom, R},
        {8, cfg.status, RW},         {9, output, RW},           {14, filter, R},             {15, inlineOutput, RW}};
    if (prescribed) {
        uses.push_back({11, dyn.prescribedMotion, R});
        uses.push_back({12, dyn.fixedSteps, R});
    }
    const auto *entry = prescribed ? "capture_controlled_contact_reports" : "capture_contact_reports";
    response.clearReports.reserve(substeps);
    response.capture.reserve(substeps);
    if (swept.capacity != 0)
        response.appendSweptReports.reserve(substeps);
    for (uint32_t substep = 0; substep < substeps; ++substep) {
        const ModelWords dispatch{b.worlds, substep, multiple ? 1u : 0u, substeps};
        const auto slot =
            b.Seed("contactReportDispatch" + std::to_string(substep), 4, &dispatch, 1, BufferUsageFlags::Uniform);
        auto clearPass = b.Dispatch("contact_reports", "clear_contact_report_counts", b.worlds,
                                    {{8, cfg.status, RW}, {10, slot, R}});
        clearPass.groupCountY = 1;
        response.clearReports.push_back(std::move(clearPass));
        uses.push_back({10, slot, R});
        response.capture.push_back(b.Bind("contact_reports", entry, cfg.contacts, uses));
        uses.pop_back();
        if (swept.capacity != 0)
            response.appendSweptReports.push_back(b.Dispatch("contact_reports", "append_swept_contact_reports",
                                                             swept.capacity,
                                                             {{0, cfg.settings, R},
                                                              {8, cfg.status, RW},
                                                              {9, output, RW},
                                                              {10, slot, R},
                                                              {13, swept.slot, R},
                                                              {14, filter, R},
                                                              {15, inlineOutput, RW}}));
    }
}

} // namespace

ContactResponse AddContactResponse(StepBuilder &b, const InxPhyGpuModel &model, const ContactSlots &stream,
                                   InxPhyGpuCollisionCapacity capacity, const InxPhyGpuContactSolver &solver,
                                   float timestep, const ContactDynamics &dyn, const std::vector<MassSolve> &massSolves,
                                   uint32_t factors, bool contactReports, uint32_t substeps,
                                   const rhi::DeviceLimits &deviceLimits,
                                   const SceneWakeWork &wake, uint32_t sceneJoints,
                                    uint32_t jointParameters,
                                   SweptContactReports swept, bool independentScene)
{
    const auto across = [count = b.worlds](uint64_t words) { return words * count; };
    auto cfg = BuildConstraintSolverConfig(b, model, stream, capacity, solver, timestep, dyn, deviceLimits, wake,
                                           sceneJoints, swept, independentScene);
    AppendContactRowBuilder(b, model, stream, dyn, wake, sceneJoints, cfg);
    AppendJointAndAxisLockRows(b, model, dyn, wake, sceneJoints, jointParameters, cfg);

    cfg.history = cfg.needsGlobalCgScratch ? b.Zero("contactSearchHistory", across(4 * uint64_t{cfg.nv})) : NoModelIndex;
    if (!cfg.islandCg && !cfg.fuseLocalSceneSolveAndAdvance) {
        std::vector<Use> seed{{0, cfg.settings, R},
                              {5, cfg.counters, R},
                              {12, dyn.smoothAcceleration, R},
                              {13, dyn.warmstart, R},
                              {14, cfg.acceleration, W}};
        if (!cfg.localCg)
            seed.push_back({23, cfg.transposeAddress, W});
        if (cfg.compactSceneCg)
            seed.insert(seed.end(), {{4, dyn.dofs, R}, {15, cfg.history, RW}, {25, wake.control->activity, R}});
        const auto *seedEntry = cfg.compactSceneCg ? "seed_scene_local_contact_acceleration"
                                : cfg.localCg      ? "seed_local_contact_acceleration"
                                                   : "seed_contact_acceleration";
        b.dispatches.push_back(wake.control ? b.BindAdmitted("contact_constraints", seedEntry, cfg.nv, seed)
                                            : b.Bind("contact_constraints", seedEntry, cfg.nv, seed));
    }

    std::array<ModelWords, 4> options{
        {{solver.iterations, solver.lineIterations, model.dimensions.layout[3], 0}, {0, substeps, 0, 0}, {}, {}}};
    cfg.indirectSlot = cfg.localCg ? NoModelIndex : b.Slot(7 * 4, BufferUsageFlags::Indirect);
    cfg.directionIndirect = cfg.localCg ? NoModelIndex : b.Slot(4, BufferUsageFlags::Indirect);
    cfg.activeWorlds = cfg.localCg ? NoModelIndex : b.Zero("contactSolveWorlds", b.worlds);
    const auto islandTileWidth =
        cfg.tiledIslandPlan ? b.Resolve("contact_cg", "scan_large_scene_island_tiles").second.workgroupSize[0] : 1;
    const uint64_t islandTiles = (uint64_t{cfg.islandBlocks} + islandTileWidth - 1) / islandTileWidth;
    cfg.islandPlanWords = cfg.tiledIslandPlan ? 7ull * cfg.islandBlocks + 6ull * (islandTiles + 1) : 0;
    const uint64_t islandSortWords = cfg.tiledIslandPlan ? uint64_t{cfg.islandBlocks} + cfg.rows : 0;
    cfg.globalIslandScratch = cfg.islandPlanWords + 4ull * cfg.largeIslandDofs + islandSortWords;
    cfg.islandWork =
        cfg.islandCg ? b.Zero("contactIslandWork", across(9ull * cfg.islandBlocks + cfg.rows + cfg.globalIslandScratch)) : NoModelIndex;

    const auto &massFactors = model.massFactors;
    auto localMassTopology = cfg.localCg ? model.massAdjacency : std::vector<uint32_t>{};
    if (cfg.localCg) {
        options[3] = {cfg.islandBlocks, static_cast<uint32_t>(localMassTopology.size()), massFactors.layout[0],
                      static_cast<uint32_t>(cfg.islandPlanWords)};
        for (auto block : massFactors.smallBlocks) {
            if (cfg.islandCg)
                block[3] = model.dofs[block[0]].indices[0];
            localMassTopology.insert(localMassTopology.end(), block.begin(), block.end());
        }
    }
    cfg.massTopology = b.Shared("massAdjacency", cfg.localCg ? localMassTopology : model.massAdjacency);
    cfg.worldState = cfg.islandCg   ? NoModelIndex
                     : wake.control ? b.AdmittedScratch("contactWorldState", across(12))
                                    : b.Slot(across(12));
    cfg.gradient = cfg.localCg ? NoModelIndex : b.Zero("contactGradient", across(cfg.nv));
    cfg.preconditioned = cfg.localCg ? NoModelIndex : b.Zero("preconditionedContactGradient", across(cfg.nv));
    cfg.products = cfg.needsGlobalCgScratch ? b.Zero("contactMassProducts", across(2 * uint64_t{cfg.nv})) : NoModelIndex;
    const bool multiple = substeps > 1;
    const uint64_t statusWords = across(uint64_t{1} + (contactReports ? substeps : 0)) + (contactReports ? 1ull : 0ull);
    cfg.status = multiple || contactReports
                     ? b.Zero("fixedStepStatus", statusWords,
                              contactReports ? BufferUsageFlags::TransferSource : BufferUsageFlags::None)
                     : b.Slot(b.worlds);

    constexpr uint32_t FirstMassBlock = 4;
    for (uint32_t index = 0; !cfg.localCg && index < massSolves.size(); ++index) {
        auto solve = BindMassSolve(b, massSolves[index], cfg.gradient, cfg.preconditioned, cfg.activeWorlds);
        options[2][index] = solve.groupCountX;
        solve.indirectArguments =
            ComputeWorkRange{cfg.indirectSlot, uint64_t{FirstMassBlock + index} * sizeof(ModelWords), ComputeIndirectArguments::ByteSize};
        cfg.precondition.push_back(std::move(solve));
    }
    cfg.hessianFactors = (cfg.needsGlobalCgScratch && (cfg.islandCg || cfg.compactSceneCg))
                             ? b.Zero("contactHessianFactors", across(36ull * cfg.islandBlocks))
                             : NoModelIndex;
    cfg.opt = b.Seed("contactSolverOptions", options.size() * 4, options.data());

    if (cfg.islandCg) {
        AppendIslandCgSolver(b, stream, solver, dyn, wake, cfg);
    } else {
        AppendGlobalAndLocalCgSolver(b, model, stream, solver, dyn, factors, contactReports, wake, cfg);
    }

    ContactResponse response{cfg.acceleration,
                             cfg.status,
                             cfg.contactTopology,
                             NoModelIndex,
                             {},
                             cfg.settings,
                             cfg.worldDefaults,
                             {},
                             0,
                             {},
                             cfg.fuseLocalSceneSolveAndAdvance,
                             cfg.contactWork};
    response.constraintSources = {cfg.settings, cfg.counters, cfg.rowStore, cfg.columnStore, cfg.constraintState,
                                  stream.records, dyn.mass, cfg.massTopology};
    response.constraintRows = cfg.rows;
    response.constraintColumns = cfg.columns;
    if (cfg.islandCg) {
        response.islands =
            SceneIslandCompletion{stream.candidateCounts, stream.counts, stream.narrowphaseStatus, cfg.remainingIslands};
    } else if (!cfg.fuseLocalSceneSolveAndAdvance) {
        std::vector<Use> uses{{0, cfg.settings, R},
                              {16, cfg.worldState, R},
                              {25, stream.candidateCounts, R},
                              {26, stream.counts, R},
                              {27, cfg.status, wake.control ? RW : W, !wake.control && !contactReports},
                              {30, stream.narrowphaseStatus, R}};
        b.dispatches.push_back(wake.control
                                   ? b.BindSelected("contact_cg", "finish_scene_contact_step", 1, std::move(uses))
                                   : b.Bind("contact_cg", "finish_contact_step", 1, uses));
    }
    AppendContactReportCapture(b, model, stream, dyn, contactReports, substeps, swept, cfg, response);
    return response;
}

} // namespace infernux::physics::inxphygpu::detail
