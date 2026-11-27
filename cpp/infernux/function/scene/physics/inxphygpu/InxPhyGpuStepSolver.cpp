// SPDX-FileCopyrightText: 2026 Infernux contributors
// SPDX-License-Identifier: Apache-2.0
//
// Sleep/wake graph propagation, constraint row emission, 3-tier primal CG island solver, and scene CCD builders.

#include "InxPhyGpuStepBuilder.h"

namespace infernux::physics::inxphygpu::detail
{

void AddSceneContinuousCollision(StepBuilder &b, const InxPhyGpuModel &model, const InxPhyGpuCollisionModel &collision,
                                 const GeometrySlots &geometry, const ContactSlots &contacts,
                                 const InxPhyGpuContactSolver &solver, uint32_t impactCapacity, uint32_t stepSizes,
                                 uint32_t dimensions, uint32_t bodies, uint32_t start, uint32_t positions,
                                 uint32_t velocities, uint32_t status, const BodyControlSlots &controls,
                                 uint32_t reportSlot)
{
    const ModelWords settings{impactCapacity, FloatWord(solver.linearCastThreshold),
                              FloatWord(solver.minimumRestitutionSpeed), collision.filterConnectedBodies};
    std::vector<ModelWords> table{settings};
    table.insert(table.end(), model.sceneContinuousCollision.begin(), model.sceneContinuousCollision.end());
    const auto rows = b.Shared("sceneCcdTable", table);
    const auto nb = model.dimensions.state[2];
    const auto motion = b.Slot(16 * uint64_t{nb} * b.worlds);
    constexpr uint64_t workers = 8, records = 1360, edges = 512;
    const auto scratch = b.Slot(4 * workers * records * b.worlds);
    const auto horizon = b.Slot(workers * edges * b.worlds);
    b.Add("scene_ccd", "prepare_scene_ccd", nb,
          {{8, dimensions, R},
           {9, bodies, R},
           {10, rows, R},
           {11, positions, R},
           {12, velocities, R},
           {13, start, R},
           {14, motion, W, true},
           {16, status, R},
           {18, controls.prescribed, R},
           {24, controls.fixedSteps, R},
           {25, stepSizes, R},
           {FixedWorldBinding, b.worldSelection, R}});
    std::vector<Use> sweep{{2, geometry.shapes, R},
                           {5, contacts.materials, R},
                           {8, dimensions, R},
                           {9, bodies, R},
                           {10, rows, R},
                           {14, motion, RW},
                           {17, geometry.geometries, R},
                           {19, contacts.pairRules, R},
                           {20, geometry.data, R},
                           {21, scratch, W},
                           {22, horizon, W}};
    const bool reporting = reportSlot != NoModelIndex;
    if (reporting)
        sweep.push_back({15, reportSlot, W});
    b.dispatches.push_back(
        b.Bind("scene_ccd", reporting ? "solve_scene_ccd_with_reports" : "solve_scene_ccd", 1, sweep, true));
    b.Add("scene_ccd", "publish_scene_ccd", nb,
          {{8, dimensions, R},
           {9, bodies, R},
           {10, rows, R},
           {11, positions, RW},
           {12, velocities, RW},
           {14, motion, R},
           {16, status, RW},
           {23, controls.activity, RW}});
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
        if (compactContacts)
            bindings.insert(bindings.end(),
                            {{9, stream->records, R}, {10, stream->counts, R}, {11, settings, R}, {12, topology, R}});
        const auto *entry =
            compactContacts
                ? (jointCount ? "propagate_compact_scene_contact_joint_wakes" : "propagate_compact_scene_contact_wakes")
                : (jointCount ? "propagate_compact_scene_joint_wakes" : "propagate_compact_scene_wakes");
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
            b.dispatches.push_back(b.BindSelected("sleep", "link_scene_joint_wakes", jointCount, std::move(edges)));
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

ContactResponse AddContactResponse(StepBuilder &b, const InxPhyGpuModel &model, const ContactSlots &stream,
                                   InxPhyGpuCollisionCapacity capacity, const InxPhyGpuContactSolver &solver,
                                   float timestep, const ContactDynamics &dyn, const std::vector<MassSolve> &massSolves,
                                   uint32_t factors, bool contactReports, uint32_t substeps,
                                   const rhi::DeviceLimits &deviceLimits,
                                   const SceneWakeWork &wake, uint32_t sceneJoints,
                                   const std::vector<InxPhyGpuStateHandoff::PoseTarget> &poseTargets,
                                   SweptContactReports swept, bool independentScene)
{
    const auto nv = model.dimensions.state[1];
    const auto nb = model.dimensions.state[2];
    const auto ng = model.dimensions.layout[0];
    const auto maxStorageBuffers = deviceLimits.maxStorageBuffersPerStage;
    if (solver.rowsPerWorld == 0 || solver.columnsPerWorld == 0 || solver.iterations == 0 || solver.lineIterations == 0)
        throw std::invalid_argument("inxphygpu contact response requires nonzero solver limits");

    std::vector<uint32_t> lockedBodies;
    uint64_t rowCapacity = solver.rowsPerWorld;
    uint64_t columnCapacity = solver.columnsPerWorld;
    for (uint32_t row = 1; row < nb; ++row) {
        const auto &body = model.bodies[row];
        const auto mask = body.subtree[3];
        if (!mask || !body.dofs[1])
            continue;
        lockedBodies.push_back(row);
        for (uint32_t axis = 0; axis < 6; ++axis) {
            if (mask & (1u << axis)) {
                ++rowCapacity;
                columnCapacity += body.dofs[1];
            }
        }
    }
    if (rowCapacity > UINT32_MAX || columnCapacity > UINT32_MAX)
        throw std::length_error("inxphygpu constraint capacity exceeds its device index range");
    const auto rows = static_cast<uint32_t>(rowCapacity);
    const auto columns = static_cast<uint32_t>(columnCapacity);
    const auto contacts = capacity.contactsPerWorld;
    const bool detectContacts = stream.rowGrid != NoModelIndex;
    const auto sceneJointCount = sceneJoints == NoModelIndex ? 0u : model.sceneJoints[0][0];
    constexpr uint32_t CompactContactWakeBindings = 15; // Includes the active-world selector.
    const bool compactContactWake = wake.control && detectContacts && contacts <= 4 * ContactSortTileSize &&
                                    nb <= 2 * CompactSceneActivityWidth &&
                                    sceneJointCount <= CompactSceneActivityWidth &&
                                    maxStorageBuffers >= CompactContactWakeBindings + (sceneJointCount != 0);
    const bool singleTileContactRows = wake.control && detectContacts && contacts <= ContactSortTileSize;
    const bool buildWithPrescribedMotion = dyn.prescribedMotion != NoModelIndex;
    constexpr uint32_t TiledContactRowBindings = 14;
    const bool tiledContactRows = detectContacts && contacts > 4 * ContactSortTileSize &&
                                  maxStorageBuffers >= TiledContactRowBindings + 2 * buildWithPrescribedMotion;
    uint32_t mergeLevels = 0;
    for (uint64_t width = ContactSortTileSize; width < contacts; width *= 2)
        ++mergeLevels;
    const uint32_t rowPhase = tiledContactRows ? ContactMergeWork + mergeLevels : 0;
    constexpr uint32_t ellipticCone = 1u;
    constexpr uint32_t implicitContactStabilization = 16u;
    constexpr uint32_t coulombFriction = 32u;
    // Scene contacts use stabilized normal rows with decoupled Coulomb friction rows.
    const uint32_t sceneContactFlags =
        ellipticCone | (wake.control ? implicitContactStabilization | coulombFriction : 0u);
    const ModelWords worldDefaults{FloatWord(timestep), FloatWord(1.0f / std::sqrt(solver.impedanceRatio)),
                                   FloatWord(solver.tolerance), FloatWord(solver.lineTolerance)};
    std::vector<ModelWords> config(b.worlds + 3, worldDefaults);
    config[0] = {ng, contacts, rows, columns};
    config[1] = {nb, nv, b.worlds, sceneContactFlags};
    config.back() = {swept.capacity, capacity.candidatesPerWorld, rowPhase, FloatWord(solver.maxPenetrationRecovery)};
    const auto settings = b.Shared("constraintSettings", config);

    std::vector<ModelWords> topology(uint64_t{ng} + nb);
    for (uint32_t geom = 0; geom < ng; ++geom) {
        const auto body = model.geometries[geom].indices[0];
        topology[geom][0] = body;
        const auto &row = model.bodies[body];
        topology[geom][1] =
            row.dofs[2] != 0 ? model.dimensions.layout[1] + row.dofs[2] - 1 : model.bodies[row.subtree[0]].hierarchy[3];
    }
    topology[ng] = {NoModelIndex, 0, 0, nb};
    for (uint32_t body = 1; body < nb; ++body) {
        const auto &record = model.bodies[body];
        const auto lastDof =
            record.dofs[1] != 0 ? record.dofs[0] + record.dofs[1] - 1 : topology[ng + record.hierarchy[0]][0];
        // For a free body the translational inverse mass at its COM is independent of world pose.
        const auto weight = independentScene && record.dofs[1] != 0 ? FloatWord(1.0f / record.inertiaMass[3]) : 0u;
        topology[ng + body] = {lastDof, record.subtree[0], weight, record.subtree[1]};
    }
    const auto contactTopology = b.Shared("contactTopology", topology);
    const auto across = [count = b.worlds](uint64_t words) { return words * count; };
    constexpr uint32_t LocalCgDofLimit = 1024; // contact_cg.slang workgroup scratch capacity (170 bodies)
    constexpr uint32_t SuperIslandMaxLocalBlocks =
        16384; // > 16,384 free bodies fan out across multi-workgroup super-CG
    constexpr uint32_t CompactWorldCgDofLimit =
        192; // <= 32 free bodies fit in one direct local workgroup without island indirects
    constexpr uint32_t LocalCgStorageBindings = 18;
    constexpr uint32_t CooperativeCgWorkgroupStorage = 26 * 1024; // Largest contact CG entry's shared scratch.
    const bool supportsCooperativeCg = deviceLimits.maxComputeWorkgroupStorageSize >= CooperativeCgWorkgroupStorage;
    const bool packedLocalCg = wake.control && b.worlds > 1 && model.sceneBodyMotion.empty();
    const auto &massFactors = model.massFactors;
    const auto islandBlocks = static_cast<uint32_t>(massFactors.smallBlocks.size());
    constexpr uint32_t CooperativeIslandStorageBindings = 16;
    const bool smallMassBlocks = massFactors.tiledBlocks.empty() && massFactors.sparseBlockCount == 0;
    const bool preferDirectLocalCg =
        dyn.allowFusedLocalAdvance && nv <= CompactWorldCgDofLimit && maxStorageBuffers >= 32u;
    const bool islandCg = supportsCooperativeCg && wake.control && !model.sceneBodyMotion.empty() && smallMassBlocks &&
                          !preferDirectLocalCg && maxStorageBuffers >= CooperativeIslandStorageBindings;
    const bool localCg = islandCg || (supportsCooperativeCg && nv <= LocalCgDofLimit && smallMassBlocks &&
                                     maxStorageBuffers >= LocalCgStorageBindings + packedLocalCg);
    const bool compactSceneCg = localCg && wake.control;
    constexpr uint32_t LocalIslandPlanBlocks = 85;
    const bool tiledIslandPlan = islandCg && (islandBlocks > LocalIslandPlanBlocks || nv > LocalCgDofLimit);
    const uint32_t largeIslandDofs = (tiledIslandPlan || nv > LocalCgDofLimit) ? nv : 0;
    // Completion counters, row/column/member counts per root, then transpose cursors.
    const uint64_t globalIslandCounters = (tiledIslandPlan ? 3ull * islandBlocks : 0) + largeIslandDofs;
    const auto remainingIslands =
        islandCg ? b.Zero("contactIslandCounts", b.worlds + 2ull + across(globalIslandCounters)) : NoModelIndex;
    const auto islandDispatch = islandCg ? b.Slot(8, BufferUsageFlags::Indirect) : NoModelIndex;
    ContactWorkSlots contactWork{};
    if (detectContacts && (!singleTileContactRows || !compactContactWake)) {
        const auto phases = ContactMergeWork + mergeLevels + tiledContactRows;
        contactWork = {b.Slot(uint64_t{phases} * (uint64_t{b.worlds} + 1)),
                       b.Slot(4 * uint64_t{phases}, BufferUsageFlags::Indirect)};
        std::vector<Use> plan{{0, settings, R},
                              {2, stream.counts, R},
                              {44, contactWork.offsets, W, true},
                              {43, contactWork.grids, W, true}};
        if (islandCg)
            plan.insert(plan.end(), {{40, remainingIslands, W}, {41, islandDispatch, W, true}});
        const auto *entry = islandCg ? "plan_scene_island_contact_work" : "plan_contact_work";
        b.dispatches.push_back(b.Bind("contact_constraints", entry, phases, plan, true));
        b.dispatches.back().groupCountY = 1;
    } else if (detectContacts && islandCg) {
        const std::array<Use, 3> reset{{{0, settings, R}, {40, remainingIslands, W}, {41, islandDispatch, W, true}}};
        b.dispatches.push_back(b.Bind("contact_constraints", "reset_contact_island_work", 1, reset, true));
        b.dispatches.back().groupCountY = 1;
    }
    if (wake.control)
        AddSceneWakeWork(b, model, dyn, wake, detectContacts ? &stream : nullptr, contactWork, settings,
                         contactTopology, sceneJoints, compactContactWake);
    const auto counters =
        detectContacts && wake.control ? b.AdmittedScratch("constraintCounts", across(2)) : b.Slot(across(2));
    auto reservations = NoModelIndex;
    const auto rowStore = b.Zero("constraintRows", across(12 * uint64_t{rows}));
    const auto columnStore = b.Zero("constraintColumns", across(2 * uint64_t{columns}));
    const auto transposeAddress =
        localCg ? NoModelIndex : b.Zero("constraintTransposeAddress", across(2 * uint64_t{nv} + 1));
    const auto transposeEntries = b.Zero("constraintTransposeEntries", across(2 * uint64_t{columns}));
    // Residual, ray, force, state, Coulomb friction bound and Hessian curvature weight per row.
    const auto constraintState = b.Zero("constraintSolveState", across(6 * uint64_t{rows}));
    const auto acceleration = b.Zero("contactAcceleration", across(nv));

    if (detectContacts) {
        reservations = b.Zero("contactReservations", across(4 * uint64_t{contacts}));
        auto order = NoModelIndex;
        const bool filterActiveSceneContacts =
            tiledContactRows && wake.control && mergeLevels != 0 && maxStorageBuffers >= 12u;
        const auto activeCounts = filterActiveSceneContacts ? b.Zero("activeContactCounts", b.worlds) : stream.counts;
        if (filterActiveSceneContacts) {
            b.Add("contact_constraints", "reset_active_contact_counts", b.worlds,
                  {{0, settings, R}, {46, activeCounts, W, true}});
            b.dispatches.back().groupCountY = 1;
            b.Add("contact_constraints", "filter_active_scene_contacts", 1,
                  {{0, settings, R},
                   {1, stream.records, R},
                   {2, stream.counts, R},
                   {3, contactTopology, R},
                   {4, dyn.dofs, R},
                   {6, reservations, W},
                   {20, order = b.Zero("contactOrder", across(uint64_t{contacts} * 2ull)), W},
                   {25, wake.control->activity, R},
                   {44, contactWork.offsets, R},
                   {46, activeCounts, RW}});
            SetContactWorkGrid(b.dispatches.back(), contactWork, ContactWakeWork);
            const auto phases = ContactMergeWork + mergeLevels + tiledContactRows;
            const std::array<Use, 4> filteredPlan{
                {{0, settings, R}, {2, activeCounts, R}, {44, contactWork.offsets, RW}, {43, contactWork.grids, RW}}};
            b.dispatches.push_back(
                b.Bind("contact_constraints", "plan_filtered_contact_work", phases, filteredPlan, true));
            b.dispatches.back().groupCountY = 1;
        }
        if (!singleTileContactRows) {
            if (order == NoModelIndex)
                order = b.Zero("contactOrder", across(uint64_t{contacts} * (mergeLevels != 0 ? 2 : 1)));
            b.Add("contact_constraints",
                  filterActiveSceneContacts ? "sort_filtered_contact_tiles" : "sort_contact_tiles", 1,
                  {{0, settings, R},
                   {1, stream.records, R},
                   {2, activeCounts, R},
                   {20, order, filterActiveSceneContacts ? RW : W},
                   {44, contactWork.offsets, R}});
            SetContactWorkGrid(b.dispatches.back(), contactWork, ContactSortWork);
            for (uint32_t level = 0; level < mergeLevels; ++level) {
                const auto merge = b.Seed("contactMerge" + std::to_string(level), 1, &level);
                b.Add("contact_constraints", "merge_contact_tiles", 1,
                      {{0, settings, R},
                       {1, stream.records, R},
                       {2, activeCounts, R},
                       {20, order, RW},
                       {22, merge, R},
                       {44, contactWork.offsets, R}});
                SetContactWorkGrid(b.dispatches.back(), contactWork, ContactMergeWork + level);
            }
        }
        const std::array<Use, 5> output{{{7, rowStore, W},
                                         {8, columnStore, W},
                                         {9, dyn.centeredDof, R},
                                         {10, dyn.subtreeCom, R},
                                         {11, dyn.velocities, R}}};
        if (tiledContactRows) {
            const auto *measureEntry = wake.control ? "measure_scene_contact_tiles" : "measure_contact_tiles";
            const auto tileWidth = b.Resolve("contact_constraints", measureEntry).second.workgroupSize[0];
            const auto prefixes = b.Zero("contactRowPrefixes", across(2ull * ((contacts - 1) / tileWidth + 1)));
            const std::vector<Use> common{
                {0, settings, R}, {1, stream.records, R}, {2, activeCounts, R},        {3, contactTopology, R},
                {4, dyn.dofs, R}, {20, order, R},         {44, contactWork.offsets, R}};
            auto measure = common;
            measure.insert(measure.end(), {{6, reservations, filterActiveSceneContacts ? RW : W}, {45, prefixes, W}});
            if (wake.control)
                measure.push_back({25, wake.control->activity, R});
            b.dispatches.push_back(b.Bind("contact_constraints", measureEntry, 1, measure));
            SetContactWorkGrid(b.dispatches.back(), contactWork, rowPhase);
            const std::array<Use, 4> scan{
                {{0, settings, R}, {5, counters, W, true}, {44, contactWork.offsets, R}, {45, prefixes, RW}}};
            b.dispatches.push_back(b.Bind("contact_constraints", "scan_contact_tiles", 1, scan, true));
            auto build = common;
            build.insert(build.end(), {{6, reservations, RW}, {45, prefixes, R}});
            build.insert(build.end(), output.begin(), output.end());
            if (buildWithPrescribedMotion)
                build.insert(build.end(), {{18, dyn.prescribedMotion, R}, {19, dyn.fixedSteps, R}});
            const auto *entry =
                buildWithPrescribedMotion ? "build_tiled_controlled_contact_rows" : "build_tiled_contact_rows";
            b.dispatches.push_back(b.Bind("contact_constraints", entry, 1, build));
            SetContactWorkGrid(b.dispatches.back(), contactWork, rowPhase);
        } else {
            // Include the packed world selector, prescribed motion and the row grid
            // for worlds that exceed one contact sort tile.
            constexpr uint32_t FusedContactRowBindings = 20;
            const bool fuseLocalRows =
                compactContactWake && buildWithPrescribedMotion && maxStorageBuffers >= FusedContactRowBindings;
            const bool needsRowDispatch = !fuseLocalRows || !singleTileContactRows;
            const auto *buildEntry = buildWithPrescribedMotion ? "build_controlled_contact_rows" : "build_contact_rows";
            auto rowTiles = NoModelIndex;
            std::vector<Use> reserve{{0, settings, R},        {1, stream.records, R}, {2, stream.counts, R},
                                     {3, contactTopology, R}, {4, dyn.dofs, R},       {5, counters, W, true},
                                     {6, reservations, W}};
            if (needsRowDispatch) {
                const auto rowGroupSize = b.Resolve("contact_constraints", buildEntry).second.workgroupSize[0];
                rowTiles = b.Zero("contactRowTiles", across((contacts - 1) / rowGroupSize + 1));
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
                        ? (singleTileContactRows ? "make_compact_scene_contact_rows" : "make_scene_contact_rows")
                        : (singleTileContactRows ? "reserve_compact_scene_contact_rows" : "reserve_scene_contact_rows");
                b.dispatches.push_back(b.BindAdmitted("contact_constraints", entry, 1, reserve));
            } else {
                b.dispatches.push_back(b.Bind("contact_constraints", "reserve_contact_rows", 1, reserve));
            }
            if (needsRowDispatch) {
                std::vector<Use> buildRows{
                    {0, settings, R}, {1, stream.records, R}, {2, stream.counts, R},        {3, contactTopology, R},
                    {4, dyn.dofs, R}, {6, reservations, R},   {27, stream.rowTileCount, R}, {28, rowTiles, R}};
                buildRows.insert(buildRows.end(), output.begin(), output.end());
                if (buildWithPrescribedMotion)
                    buildRows.insert(buildRows.end(), {{18, dyn.prescribedMotion, R}, {19, dyn.fixedSteps, R}});
                auto contactRows = b.Bind("contact_constraints", buildEntry, 1, buildRows);
                contactRows.groupCountY = 1;
                contactRows.indirectArguments = ComputeWorkRange{stream.rowGrid, 0, ComputeIndirectArguments::ByteSize};
                b.dispatches.push_back(std::move(contactRows));
            }
        }
    } else {
        std::vector<Use> reset{{0, settings, R}, {5, counters, W, true}};
        if (islandCg)
            reset.insert(reset.end(), {{40, remainingIslands, W}, {41, islandDispatch, W, true}});
        const auto *entry = islandCg ? "reset_island_constraint_rows" : "reset_constraint_rows";
        auto dispatch = b.Bind("contact_constraints", entry, b.worlds, reset);
        dispatch.groupCountY = 1;
        LinearGrid(dispatch);
        b.dispatches.push_back(std::move(dispatch));
    }
    uint32_t jointParameters = NoModelIndex;
    if (!model.sceneJoints.empty()) {
        const auto jointCount = model.sceneJoints[0][0];
        const auto parameterRows = model.sceneJoints[0][1];
        const auto sixCount = model.sceneJoints[0][2];
        jointParameters = b.SeedWorlds("sceneJointParameters", parameterRows, model.initial,
                                       &InxPhyGpuWorldInitialState::sceneJointParameters);
        auto &initial = b.initial.back().data;
        for (const auto &target : poseTargets) {
            if (target.world >= b.worlds || target.offset >= parameterRows)
                throw std::invalid_argument("inxphygpu pose target handoff exceeds its scene joint layout");
            const auto offset = (uint64_t{target.world} * parameterRows + target.offset) * sizeof(ModelWords);
            std::memcpy(initial.data() + offset, target.orientation.data(), sizeof(ModelWords));
        }
        if (dyn.prescribedMotion != NoModelIndex)
            b.AddAdmitted("spatial_constraints", "write_scene_prescribed_velocities", nb,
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
                {0, settings, R},          {1, sceneJoints, R},     {3, dyn.bodyPose, R},
                {4, dyn.subtreeCom, R},    {5, counters, RW},       {6, dyn.centeredDof, R},
                {7, rowStore, W},          {8, columnStore, W},     {9, dyn.centeredDofDerivative, R},
                {10, dyn.bodyVelocity, R}, {11, dyn.velocities, R}, {17, jointParameters, R}};
            if (wake.control)
                bindings.insert(bindings.end(), {{12, dyn.bodyModel, R}, {18, wake.control->activity, R}});
            b.dispatches.push_back(wake.control ? b.BindAdmitted("spatial_constraints", entry, count, bindings)
                                                : b.Bind("spatial_constraints", entry, count, bindings));
        };
        addJoints(wake.control ? "emit_controlled_scene_joint_rows" : "emit_scene_joint_rows", jointCount - sixCount);
        addJoints(wake.control ? "emit_controlled_scene_six_dof_rows" : "emit_scene_six_dof_rows", sixCount);
    }
    if (!lockedBodies.empty()) {
        const auto bodyRows = b.Shared("sceneLockedBodies", lockedBodies);
        std::vector<Use> bindings{{0, settings, R},          {3, dyn.bodyPose, R},   {5, counters, RW},
                                  {6, dyn.centeredDof, R},   {7, rowStore, W},       {8, columnStore, W},
                                  {10, dyn.bodyVelocity, R}, {12, dyn.bodyModel, R}, {22, bodyRows, R}};
        if (wake.control)
            bindings.push_back({18, wake.control->activity, R});
        const auto *entry = wake.control ? "emit_controlled_scene_axis_locks" : "emit_scene_axis_locks";
        const auto count = static_cast<uint32_t>(lockedBodies.size());
        b.dispatches.push_back(wake.control ? b.BindAdmitted("spatial_constraints", entry, count, bindings)
                                            : b.Bind("spatial_constraints", entry, count, bindings));
    }
    const auto history = b.Zero("contactSearchHistory", across(4 * uint64_t{nv}));
    constexpr uint32_t FusedLocalAdvanceStorageBindings = 32;
    const bool fuseLocalSceneSolveAndAdvance = !islandCg && localCg && compactSceneCg && dyn.allowFusedLocalAdvance &&
                                               (!contactReports || !detectContacts) &&
                                               maxStorageBuffers >= FusedLocalAdvanceStorageBindings;
    if (!islandCg && !fuseLocalSceneSolveAndAdvance) {
        std::vector<Use> seed{{0, settings, R},
                              {5, counters, R},
                              {12, dyn.smoothAcceleration, R},
                              {13, dyn.warmstart, R},
                              {14, acceleration, W}};
        if (!localCg)
            seed.push_back({23, transposeAddress, W});
        if (compactSceneCg)
            seed.insert(seed.end(), {{4, dyn.dofs, R}, {15, history, RW}, {25, wake.control->activity, R}});
        const auto *seedEntry = compactSceneCg ? "seed_scene_local_contact_acceleration"
                                : localCg      ? "seed_local_contact_acceleration"
                                               : "seed_contact_acceleration";
        b.dispatches.push_back(wake.control ? b.BindAdmitted("contact_constraints", seedEntry, nv, seed)
                                            : b.Bind("contact_constraints", seedEntry, nv, seed));
    }
    std::array<ModelWords, 4> options{
        {{solver.iterations, solver.lineIterations, model.dimensions.layout[3], 0}, {0, substeps, 0, 0}, {}, {}}};
    const auto indirectSlot = localCg ? NoModelIndex : b.Slot(7 * 4, BufferUsageFlags::Indirect);
    const auto directionIndirect = localCg ? NoModelIndex : b.Slot(4, BufferUsageFlags::Indirect);
    const auto activeWorlds = localCg ? NoModelIndex : b.Zero("contactSolveWorlds", b.worlds);
    const auto islandTileWidth =
        tiledIslandPlan ? b.Resolve("contact_cg", "scan_large_scene_island_tiles").second.workgroupSize[0] : 1;
    const uint64_t islandTiles = (uint64_t{islandBlocks} + islandTileWidth - 1) / islandTileWidth;
    // Per-root offsets, per-block roots, tile prefixes, world queue bases and transpose scratch.
    const uint64_t islandPlanWords = tiledIslandPlan ? 6ull * islandBlocks + 5ull * (islandTiles + 1) : 0;
    const uint64_t islandSortWords = tiledIslandPlan ? uint64_t{islandBlocks} + rows : 0;
    const uint64_t globalIslandScratch = islandPlanWords + 4ull * largeIslandDofs + islandSortWords;
    const auto islandWork =
        islandCg ? b.Zero("contactIslandWork", across(8ull * islandBlocks + rows + globalIslandScratch)) : NoModelIndex;
    enum DispatchExtent : uint32_t
    {
        Worlds,
        Dofs,
        Rows,
        RowsOrDofs,
        FirstMassBlock
    };
    const auto grid = [indirectSlot](uint32_t item) {
        return ComputeWorkRange{indirectSlot, uint64_t{item} * sizeof(ModelWords), ComputeIndirectArguments::ByteSize};
    };
    auto localMassTopology = localCg ? model.massAdjacency : std::vector<uint32_t>{};
    if (localCg) {
        options[3] = {islandBlocks, static_cast<uint32_t>(localMassTopology.size()), massFactors.layout[0],
                      static_cast<uint32_t>(islandPlanWords)};
        for (auto block : massFactors.smallBlocks) {
            if (islandCg)
                block[3] = model.dofs[block[0]].indices[0];
            localMassTopology.insert(localMassTopology.end(), block.begin(), block.end());
        }
    }
    const auto massTopology = b.Shared("massAdjacency", localCg ? localMassTopology : model.massAdjacency);
    const auto worldState = islandCg       ? NoModelIndex
                            : wake.control ? b.AdmittedScratch("contactWorldState", across(12))
                                           : b.Slot(across(12));
    const auto gradient = localCg ? NoModelIndex : b.Zero("contactGradient", across(nv));
    const auto preconditioned = localCg ? NoModelIndex : b.Zero("preconditionedContactGradient", across(nv));
    const auto products = b.Zero("contactMassProducts", across(2 * uint64_t{nv}));
    const bool multiple = substeps > 1;
    const auto status = multiple || contactReports
                            ? b.Zero("fixedStepStatus", across(uint64_t{1} + (contactReports ? substeps : 0)),
                                     contactReports ? BufferUsageFlags::TransferSource : BufferUsageFlags::None)
                            : b.Slot(b.worlds);
    std::vector<ComputeWorkDispatch> precondition;
    for (uint32_t index = 0; !localCg && index < massSolves.size(); ++index) {
        auto solve = BindMassSolve(b, massSolves[index], gradient, preconditioned, activeWorlds);
        options[2][index] = solve.groupCountX;
        solve.indirectArguments = grid(FirstMassBlock + index);
        precondition.push_back(std::move(solve));
    }
    // Controlled scene solves factor each body's 6x6 Hessian block into separate storage so the
    // mass factors keep their meaning for the rest of the step.
    const auto hessianFactors =
        (islandCg || compactSceneCg) ? b.Zero("contactHessianFactors", across(36ull * islandBlocks)) : NoModelIndex;
    const auto opt = b.Seed("contactSolverOptions", options.size() * 4, options.data());
    if (islandCg) {
        const bool hasSuperIslands = tiledIslandPlan && islandBlocks > SuperIslandMaxLocalBlocks;
        uint32_t superHeader = NoModelIndex;
        uint32_t superState = NoModelIndex;
        uint32_t superPartials = NoModelIndex;
        uint32_t superDispatches = NoModelIndex;
        uint32_t superDotDispatch = NoModelIndex;
        uint32_t superResetDispatch = NoModelIndex;
        uint32_t superSearchDispatch = NoModelIndex;
        if (hasSuperIslands) {
            constexpr uint32_t minSuperBlocks = SuperIslandMaxLocalBlocks + 1;
            const uint64_t maxSuperPerWorld = islandBlocks / minSuperBlocks + 1;
            const uint64_t maxSuperTotal = uint64_t{b.worlds} * maxSuperPerWorld;
            const uint64_t maxDofTilesPerWorld = (islandBlocks + 31ull) / 32ull + maxSuperPerWorld;
            const uint64_t maxRowTilesPerWorld = (rows + 255ull) / 256ull + maxSuperPerWorld;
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
        if (tiledIslandPlan) {
            const auto plan = [&](std::string_view entry, uint32_t extent, std::vector<Use> work) {
                std::vector<Use> bindings{{0, settings, R}, {1, opt, R}, {2, counters, R}, {33, islandWork, RW}};
                bindings.insert(bindings.end(), work.begin(), work.end());
                b.dispatches.push_back(b.BindSelected("contact_cg", entry, extent, std::move(bindings)));
            };
            plan("reset_large_scene_island_counts", islandBlocks,
                 {{11, massTopology, R}, {34, remainingIslands, W}, {35, dyn.bodyModel, R}, {36, wake.groups, R}});
            plan("count_large_scene_island_members", islandBlocks,
                 {{3, rowStore, R}, {4, columnStore, R}, {34, remainingIslands, RW}});
            plan("scan_large_scene_island_tiles", islandBlocks, {{34, remainingIslands, RW}});
            plan("allocate_large_scene_island_ranges", 1, {{34, remainingIslands, RW}, {41, islandDispatch, RW}});
            std::vector<Use> scatterUses{{3, rowStore, R},       {4, columnStore, R},
                                         {8, acceleration, W},   {34, remainingIslands, RW},
                                         {38, dyn.warmstart, R}, {39, dyn.smoothAcceleration, R}};
            if (hasSuperIslands) {
                scatterUses.insert(scatterUses.end(),
                                   {{46, superHeader, RW}, {47, superState, RW}, {49, superDispatches, RW}});
            }
            plan(hasSuperIslands ? "scatter_super_scene_islands" : "scatter_large_scene_islands", islandBlocks,
                 std::move(scatterUses));
        } else {
            b.dispatches.push_back(b.BindSelected("contact_cg", "plan_scene_contact_islands", 1,
                                                  {{0, settings, R},
                                                   {1, opt, R},
                                                   {2, counters, R},
                                                   {3, rowStore, R},
                                                   {4, columnStore, R},
                                                   {8, acceleration, W},
                                                   {11, massTopology, R},
                                                   {33, islandWork, RW},
                                                   {34, remainingIslands, RW},
                                                   {35, dyn.bodyModel, R},
                                                   {36, wake.groups, R},
                                                   {38, dyn.warmstart, R},
                                                   {39, dyn.smoothAcceleration, R},
                                                   {41, islandDispatch, RW}}));
        }
        std::vector<Use> solve{{0, settings, R},           {1, opt, R},
                               {3, rowStore, R},           {4, columnStore, R},
                               {5, stream.records, R},     {6, constraintState, RW},
                               {8, acceleration, RW},      {9, dyn.smoothForce, R},
                               {10, dyn.mass, R},
                               {34, remainingIslands, RW}, {39, dyn.smoothAcceleration, R},
                               {33, islandWork, R}};
        solve.push_back({11, massTopology, R});
        auto packed = b.Bind("contact_cg", "cg_solve_packed_scene_islands", 1, solve);
        packed.indirectArguments = ComputeWorkRange{islandDispatch, 0, ComputeIndirectArguments::ByteSize};
        b.dispatches.push_back(std::move(packed));
        solve.pop_back();
        // Cooperative islands solve across 256 lanes in workgroup shared SRAM when <= LocalCgDofLimit DOFs
        // (up to 170 bodies) and fall back to islandWork global scratch inside the same dispatch above that.
        solve.back().access = RW;
        solve.insert(solve.end(),
                     {{15, history, RW}, {17, products, RW}, {19, hessianFactors, RW}, {24, transposeEntries, RW}});
        const auto *coopEntry = largeIslandDofs ? "cg_solve_large_scene_islands" : "cg_solve_scene_islands";
        auto cooperative = b.Bind("contact_cg", coopEntry, 1, solve);
        cooperative.indirectArguments =
            ComputeWorkRange{islandDispatch, sizeof(ModelWords), ComputeIndirectArguments::ByteSize};
        b.dispatches.push_back(std::move(cooperative));

        if (hasSuperIslands) {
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

            addSuper("super_zero_cursors", 1,
                     {{0, settings, R},
                      {1, opt, R},
                      {8, acceleration, R},
                      {9, dyn.smoothForce, R},
                      {10, dyn.mass, R},
                      {15, history, W},
                      {17, products, RW},
                      {33, islandWork, R},
                      {34, remainingIslands, RW},
                      {39, dyn.smoothAcceleration, R},
                      {46, superHeader, R},
                      {47, superState, R},
                      {48, superPartials, RW}});
            addSuper("super_count_and_init_rows", 4,
                     {{0, settings, R},
                      {1, opt, R},
                      {3, rowStore, R},
                      {4, columnStore, R},
                      {5, stream.records, R},
                      {6, constraintState, RW},
                      {8, acceleration, R},
                      {15, history, R},
                      {33, islandWork, R},
                      {34, remainingIslands, RW},
                      {46, superHeader, R},
                      {47, superState, R},
                      {48, superPartials, W}});
            addSuper("super_scan_transpose_tiles", 1,
                     {{0, settings, R},
                      {1, opt, R},
                      {33, islandWork, RW},
                      {34, remainingIslands, RW},
                      {46, superHeader, R},
                      {47, superState, R},
                      {48, superPartials, RW}});
            addSuper("super_finalize_transpose_prefix", 2,
                     {{0, settings, R},
                      {1, opt, R},
                      {42, superDotDispatch, W},
                      {44, superResetDispatch, RW},
                      {45, superSearchDispatch, W},
                      {46, superHeader, RW},
                      {47, superState, RW},
                      {48, superPartials, RW}});
            addSuper("super_scatter_transpose", 4,
                     {{0, settings, R},
                      {1, opt, R},
                      {3, rowStore, R},
                      {4, columnStore, R},
                      {24, transposeEntries, RW},
                      {33, islandWork, R},
                      {34, remainingIslands, RW},
                      {46, superHeader, R},
                      {47, superState, R},
                      {48, superPartials, R}});
            addSuperCtrl("super_reset_warmstart", superResetDispatch,
                         {{0, settings, R},
                          {1, opt, R},
                          {3, rowStore, R},
                          {4, columnStore, R},
                          {5, stream.records, R},
                          {6, constraintState, RW},
                          {8, acceleration, RW},
                          {10, dyn.mass, R},
                          {17, products, RW},
                          {33, islandWork, R},
                          {39, dyn.smoothAcceleration, R},
                          {46, superHeader, R},
                          {47, superState, R}});

            const uint32_t lineRounds = std::min<uint32_t>(4u, solver.lineIterations);
            const uint32_t superIterations = solver.iterations;
            constexpr uint32_t hessianRefreshIterations = 3u;
            for (uint32_t iteration = 0; iteration <= superIterations; ++iteration) {
                const bool first = iteration == 0;
                const bool refactor = iteration < hessianRefreshIterations;
                std::vector<Use> superGradUses{{0, settings, R},
                                               {1, opt, R},
                                               {6, constraintState, R},
                                               {9, dyn.smoothForce, R},
                                               {15, history, R},
                                               {17, products, R},
                                               {19, hessianFactors, refactor ? RW : R},
                                               {24, transposeEntries, first ? RW : R},
                                               {33, islandWork, RW},
                                               {46, superHeader, R},
                                               {47, superState, R},
                                               {48, superPartials, RW}};
                // Leading iterations assemble each body's 6x6 Hessian block from L1-cached transpose lists.
                if (refactor)
                    superGradUses.push_back({10, dyn.mass, R});
                const char *gradEntry = first      ? "super_fused_first_grad_precond_dot"
                                        : refactor ? "super_refactor_grad_precond_dot"
                                                   : "super_fused_grad_precond_dot";
                addSuper(gradEntry, 3, std::move(superGradUses));
                addSuperCtrl("super_finalize_dot", superDotDispatch,
                             {{0, settings, R},
                              {1, opt, R},
                              {34, remainingIslands, RW},
                              {45, superSearchDispatch, RW},
                              {46, superHeader, RW},
                              {47, superState, RW},
                              {48, superPartials, R},
                              {49, superDispatches, RW}});
                if (iteration == superIterations)
                    break;
                addSuper("super_update_dir_and_mass_ray", 3,
                         {{0, settings, R},
                          {1, opt, R},
                          {9, dyn.smoothForce, R},
                          {10, dyn.mass, R},
                          {15, history, RW},
                          {17, products, RW},
                          {33, islandWork, R},
                          {46, superHeader, R},
                          {47, superState, R},
                          {48, superPartials, RW}});
                addSuper("super_write_ray_and_eval_origin", 4,
                         {{0, settings, R},
                          {1, opt, R},
                          {3, rowStore, R},
                          {4, columnStore, R},
                          {5, stream.records, R},
                          {6, constraintState, RW},
                          {15, history, R},
                          {33, islandWork, R},
                          {46, superHeader, R},
                          {47, superState, R},
                          {48, superPartials, RW}});
                addSuperCtrl("super_begin_line_search", superSearchDispatch,
                             {{0, settings, R},
                              {1, opt, R},
                              {46, superHeader, RW},
                              {47, superState, RW},
                              {48, superPartials, R},
                              {49, superDispatches, RW}});
                for (uint32_t r = 0; r < lineRounds; ++r) {
                    addSuper("super_eval_ray_quad", 6,
                             {{0, settings, R},
                              {1, opt, R},
                              {3, rowStore, R},
                              {5, stream.records, R},
                              {6, constraintState, R},
                              {33, islandWork, R},
                              {46, superHeader, R},
                              {47, superState, R},
                              {48, superPartials, RW}});
                    addSuperCtrl("super_step_ray_quad", superSearchDispatch,
                                 {{0, settings, R},
                                  {1, opt, R},
                                  {46, superHeader, RW},
                                  {47, superState, RW},
                                  {48, superPartials, R},
                                  {49, superDispatches, RW}});
                }
                addSuper("super_apply_step", 5,
                         {{0, settings, R},
                          {3, rowStore, R},
                          {5, stream.records, R},
                          {6, constraintState, RW},
                          {8, acceleration, RW},
                          {15, history, R},
                          {17, products, RW},
                          {33, islandWork, R},
                          {46, superHeader, R},
                          {47, superState, RW}});
            }
        }
    } else if (fuseLocalSceneSolveAndAdvance) {
        const bool dampedAdvance = dyn.sceneMotion != NoModelIndex;
        std::vector<Use> bindings{{0, settings, R},
                                  {1, opt, R},
                                  {2, counters, R},
                                  {3, rowStore, R},
                                  {4, columnStore, R},
                                  {5, stream.records, R},
                                  {6, constraintState, RW},
                                  {8, acceleration, RW},
                                  {9, dyn.smoothForce, R},
                                  {10, dyn.mass, R},
                                  {11, massTopology, R},
                                  {15, history, RW},
                                  {17, products, RW},
                                  {19, hessianFactors, RW},
                                  {24, transposeEntries, RW},
                                  {25, stream.candidateCounts, R},
                                  {26, stream.counts, R},
                                  {27, status, RW, !wake.control && !contactReports},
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
        if (dampedAdvance) {
            bindings.push_back({35, dyn.bodyModel, R});
            bindings.push_back({58, dyn.sceneMotion, R});
        }
        const auto *fusedEntry =
            dampedAdvance ? "cg_seed_solve_and_advance_damped_local_scene" : "cg_seed_solve_and_advance_local_scene";
        b.dispatches.push_back(b.BindSelected("contact_cg", fusedEntry, 1, std::move(bindings), true));
    } else if (localCg) {
        const auto *entry = compactSceneCg ? "cg_solve_local_scene_blocks" : "cg_solve_local_blocks";
        const std::initializer_list<Use> bindings{
            {0, settings, R},
            {1, opt, R},
            {2, counters, R},
            {3, rowStore, R},
            {4, columnStore, R},
            {5, stream.records, R},
            {6, constraintState, RW},
            {8, acceleration, RW},
            {9, dyn.smoothForce, R},
            {10, dyn.mass, R},
            {11, massTopology, R},
            {15, history, RW},
            {16, worldState, W, true},
            {17, products, RW},
            {compactSceneCg ? 19u : 18u, compactSceneCg ? hessianFactors : factors, compactSceneCg ? RW : R},
            {24, transposeEntries, RW},
            {39, dyn.smoothAcceleration, R}};
        b.dispatches.push_back(wake.control ? b.BindAdmitted("contact_cg", entry, 1, bindings)
                                            : b.Bind("contact_cg", entry, 1, bindings));
    } else {
        const auto bindActive = [&](std::string_view entry, uint32_t jobs, std::vector<Use> uses) {
            uses.push_back({PackedWorldBinding, activeWorlds, R});
            return b.Bind("contact_cg", entry, jobs, uses, false, true);
        };
        const auto addActive = [&](std::string_view entry, uint32_t jobs, std::vector<Use> uses,
                                   DispatchExtent extent) {
            auto dispatch = bindActive(entry, jobs, std::move(uses));
            dispatch.indirectArguments = grid(extent);
            b.dispatches.push_back(std::move(dispatch));
        };
        std::vector<Use> begin{{0, settings, R},  {1, opt, R},           {2, counters, R},
                               {10, dyn.mass, R}, {11, massTopology, R}, {16, worldState, W, true}};
        if (wake.control) {
            b.dispatches.push_back(b.BindSelected("contact_cg", "begin_contact_cg", 1, std::move(begin)));
        } else {
            begin.push_back({FixedWorldBinding, b.worldSelection, R});
            b.dispatches.push_back(b.Bind("contact_cg", "begin_contact_cg", 1, begin));
        }
        b.Add("contact_cg", "prepare_contact_solve_dispatches", 1,
              {{0, settings, R},
               {1, opt, R},
               {16, worldState, R},
               {28, indirectSlot, W, true},
               {29, directionIndirect, W, true},
               {32, activeWorlds, W},
               {FixedWorldBinding, b.worldSelection, R}});
        b.dispatches.back().groupCountY = 1;
        addActive(
            "count_cg_transpose", rows,
            {{0, settings, R}, {3, rowStore, R}, {4, columnStore, R}, {16, worldState, R}, {23, transposeAddress, RW}},
            Rows);
        addActive("prefix_cg_transpose", 1, {{0, settings, R}, {16, worldState, R}, {23, transposeAddress, RW}},
                  Worlds);
        addActive("scatter_cg_transpose", rows,
                  {{0, settings, R},
                   {3, rowStore, R},
                   {4, columnStore, R},
                   {16, worldState, R},
                   {23, transposeAddress, RW},
                   {24, transposeEntries, W}},
                  Rows);
        addActive("cg_initialize_constraint_residuals", rows,
                  {{0, settings, R},
                   {3, rowStore, R},
                   {4, columnStore, R},
                   {5, stream.records, R},
                   {6, constraintState, W},
                   {8, acceleration, R},
                   {16, worldState, R}},
                  Rows);
        addActive("cg_initial_mass_product", nv,
                  {{0, settings, R},
                   {1, opt, R},
                   {8, acceleration, R},
                   {10, dyn.mass, R},
                   {11, massTopology, R},
                   {16, worldState, R},
                   {17, products, W}},
                  Dofs);

        constexpr uint32_t FullSearchStorageBindings = 14;
        constexpr uint32_t LineSearchApplyStorageBindings = 11;
        const bool fusedApply = maxStorageBuffers >= LineSearchApplyStorageBindings;
        std::optional<ComputeWorkDispatch> massSearch;
        ComputeWorkDispatch search;
        if (maxStorageBuffers >= FullSearchStorageBindings) {
            search = bindActive("cg_search_apply_step", 1,
                                {{0, settings, R},
                                 {1, opt, R},
                                 {3, rowStore, R},
                                 {4, columnStore, R},
                                 {5, stream.records, R},
                                 {6, constraintState, RW},
                                 {8, acceleration, RW},
                                 {9, dyn.smoothForce, R},
                                 {10, dyn.mass, R},
                                 {11, massTopology, R},
                                 {15, history, R},
                                 {16, worldState, RW},
                                 {17, products, RW}});
        } else {
            massSearch = bindActive("cg_ray_mass_and_gauss", 1,
                                    {{0, settings, R},
                                     {1, opt, R},
                                     {9, dyn.smoothForce, R},
                                     {10, dyn.mass, R},
                                     {11, massTopology, R},
                                     {15, history, R},
                                     {16, worldState, RW},
                                     {17, products, RW}});
            massSearch->indirectArguments = grid(Worlds);
            std::vector<Use> uses{{0, settings, R},       {1, opt, R},
                                  {3, rowStore, R},       {4, columnStore, R},
                                  {5, stream.records, R}, {6, constraintState, RW},
                                  {15, history, R},       {16, worldState, RW}};
            if (fusedApply) {
                uses.push_back({8, acceleration, RW});
                uses.push_back({17, products, RW});
            }
            search = bindActive(fusedApply ? "cg_line_search_apply_step" : "cg_line_search", 1, std::move(uses));
        }
        search.indirectArguments = grid(Worlds);

        // A fixed recipe records the upper bound. Each world's progress controls its device work.
        for (uint32_t iteration = 0; iteration <= solver.iterations; ++iteration) {
            const bool first = iteration == 0;
            addActive(first ? "cg_project_first_gradient" : "cg_project_gradient", nv,
                      {{0, settings, R},
                       {6, constraintState, R},
                       {9, dyn.smoothForce, R},
                       {12, gradient, W},
                       {16, worldState, R},
                       {17, products, R},
                       {23, transposeAddress, R},
                       {24, transposeEntries, first ? RW : R}},
                      Dofs);
            b.dispatches.insert(b.dispatches.end(), precondition.begin(), precondition.end());
            auto direction = bindActive("cg_search_direction", 1,
                                        {{0, settings, R},
                                         {1, opt, R},
                                         {12, gradient, R},
                                         {13, preconditioned, R},
                                         {15, history, RW},
                                         {16, worldState, RW},
                                         {28, indirectSlot, RW}});
            // This dispatch updates the consumer grids, so its own arguments
            // live in a separate allocation on both Vulkan and WebGPU.
            direction.indirectArguments = ComputeWorkRange{directionIndirect, 0, ComputeIndirectArguments::ByteSize};
            b.dispatches.push_back(std::move(direction));
            if (iteration == solver.iterations)
                break;
            if (massSearch)
                b.dispatches.push_back(*massSearch);
            b.dispatches.push_back(search);
            if (!fusedApply) {
                addActive("cg_apply_step", std::max(nv, rows),
                          {{0, settings, R},
                           {3, rowStore, R},
                           {5, stream.records, R},
                           {6, constraintState, RW},
                           {8, acceleration, RW},
                           {15, history, R},
                           {16, worldState, R},
                           {17, products, RW}},
                          RowsOrDofs);
            }
        }
    }
    ContactResponse response{acceleration,
                             status,
                             contactTopology,
                             NoModelIndex,
                             {},
                             jointParameters,
                             settings,
                             worldDefaults,
                             {},
                             0,
                             {},
                             fuseLocalSceneSolveAndAdvance,
                             contactWork};
    if (islandCg) {
        response.islands =
            SceneIslandCompletion{stream.candidateCounts, stream.counts, stream.narrowphaseStatus, remainingIslands};
    } else if (!fuseLocalSceneSolveAndAdvance) {
        std::vector<Use> uses{{0, settings, R},
                              {16, worldState, R},
                              {25, stream.candidateCounts, R},
                              {26, stream.counts, R},
                              {27, status, wake.control ? RW : W, !wake.control && !contactReports},
                              {30, stream.narrowphaseStatus, R}};
        b.dispatches.push_back(wake.control
                                   ? b.BindSelected("contact_cg", "finish_scene_contact_step", 1, std::move(uses))
                                   : b.Bind("contact_cg", "finish_contact_step", 1, uses));
    }
    if (contactReports && detectContacts) {
        const auto reportCapacity = uint64_t{contacts} + swept.capacity;
        const auto output =
            b.Zero("contactReports", across(24 * reportCapacity * substeps), BufferUsageFlags::TransferSource);
        response.reportRecords = output;
        response.reportCapacity = static_cast<uint32_t>(reportCapacity);
        const bool prescribed = dyn.prescribedMotion != NoModelIndex;
        std::vector<Use> uses{
            {0, settings, R},     {1, stream.records, R},  {2, stream.counts, R},    {3, contactTopology, R},
            {4, reservations, R}, {5, constraintState, R}, {6, dyn.bodyVelocity, R}, {7, dyn.subtreeCom, R},
            {8, status, RW},      {9, output, W}};
        if (prescribed)
            uses.push_back({11, dyn.prescribedMotion, R});
        if (prescribed)
            uses.push_back({12, dyn.fixedSteps, R});
        const auto *entry = prescribed ? "capture_controlled_contact_reports" : "capture_contact_reports";
        response.capture.reserve(substeps);
        if (swept.capacity != 0)
            response.appendSweptReports.reserve(substeps);
        for (uint32_t substep = 0; substep < substeps; ++substep) {
            // The prepared dispatch owns its report slice. The solver clock may
            // advance independently before publication.
            const ModelWords dispatch{b.worlds, substep, multiple ? 1u : 0u, 0};
            const auto slot =
                b.Seed("contactReportDispatch" + std::to_string(substep), 4, &dispatch, 1, BufferUsageFlags::Uniform);
            uses.push_back({10, slot, R});
            response.capture.push_back(b.Bind("contact_reports", entry, contacts, uses));
            uses.pop_back();
            if (swept.capacity != 0)
                response.appendSweptReports.push_back(b.Dispatch("contact_reports", "append_swept_contact_reports",
                                                                 swept.capacity,
                                                                 {{0, settings, R},
                                                                  {2, stream.counts, R},
                                                                  {8, status, RW},
                                                                  {9, output, W},
                                                                  {10, slot, R},
                                                                  {13, swept.slot, R}}));
        }
    }
    return response;
}

} // namespace infernux::physics::inxphygpu::detail
