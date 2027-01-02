// SPDX-FileCopyrightText: 2026 Infernux contributors
// SPDX-License-Identifier: Apache-2.0
//
// Sleep/wake graph propagation, constraint row emission, AVBD contact solving, and scene CCD.

#include "InxPhyGpuAvbdReduced.h"
#include "InxPhyGpuStepBuilder.h"

namespace infernux::physics::inxphygpu::detail
{

SceneCcdSlots PrepareSceneContinuousCollision(StepBuilder &b, const InxPhyGpuModel &model,
                                              const InxPhyGpuCollisionModel &collision,
                                              const InxPhyGpuContactSolver &solver, uint32_t impactCapacity,
                                              uint32_t positions)
{
    const uint32_t flags = (collision.filterConnectedBodies ? INX_CCD_FILTER_CONNECTED : 0u) |
                           (solver.conservativeCcd ? INX_CCD_CONSERVATIVE : 0u);
    const ModelWords settings{impactCapacity, FloatWord(solver.linearCastThreshold),
                              FloatWord(solver.minimumRestitutionSpeed), flags};
    // Packed CCD table: settings, state/layout dimensions, section offsets,
    // world and material strides, and body rows. Offsets address uint4 records; the embedded
    // ray records retain their relative offsets and sweep indices stay scalar.
    std::vector<ModelWords> table{
        settings, model.dimensions.state, model.dimensions.layout, {}, {0, 0, b.worlds, b.sceneMaterialStride}};
    table.insert(table.end(), model.sceneContinuousCollision.begin(), model.sceneContinuousCollision.end());
    const auto nb = model.dimensions.state[2];
    const auto ng = model.dimensions.layout[0];
    const auto &motions = model.sceneContinuousCollision;
    bool angular = false;
    bool needsDynamicTargets = false;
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
            if (row[2] != 0) {
                sweepIndex.push_back(geom);
                needsDynamicTargets |= row[2] >= 2;
            }
            const auto kind = collision.shapes[geom].type[0];
            if (!angular && row[0] != NoModelIndex && kind >= InxPhyGpuGeometryType::Sphere &&
                kind <= InxPhyGpuGeometryType::Hull) {
                const auto &offset = model.geometries[geom].pose.position;
                const auto &center = model.bodies[body].inertiaPose.position;
                angular = kind != InxPhyGpuGeometryType::Sphere || b.worldBodiesVary ||
                          collision.bounds[geom].center != ModelVector{} ||
                          !std::equal(offset.begin(), offset.begin() + 3, center.begin());
            }
        }
    }
    sweepIndex[0] = static_cast<uint32_t>(sweepIndex.size() - sourceOffset);
    // Continuous sources only sweep against static, kinematic and
    // continuous-dynamic targets. A continuous-dynamic source can hit every body.
    const auto targetHeader = sweepIndex.size();
    sweepIndex.push_back(needsDynamicTargets ? NoModelIndex : 0u);
    if (!needsDynamicTargets) {
        for (uint32_t geom = 0; geom < ng; ++geom) {
            const auto body = model.geometries[geom].indices[0];
            if (body < motions.size() && motions[body][1] == NoModelIndex && (collision.pairRules[geom][2] & 2u) == 0)
                sweepIndex.push_back(geom);
        }
        sweepIndex[targetHeader] = static_cast<uint32_t>(sweepIndex.size() - targetHeader - 1u);
    }
    const auto &index = b.EnsureRayIndex(model, collision);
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

    // Secondary impacts can promote initially discrete bodies, including reduced links.
    const auto isReduced = [](const auto &row) { return row[0] == NoModelIndex && row[1] != NoModelIndex; };
    if (std::none_of(motions.begin(), motions.end(), isReduced)) {
        if (angular)
            table[0][3] |= INX_CCD_HAS_ANGULAR;
        return {b.Shared("sceneCcdTable", table),
                NoModelIndex,
                index.nodeCount,
                index.refitSubtrees,
                index.refitRoot,
                impactCapacity,
                angular};
    }

    table[3][2] = tableOffset();
    static_assert(sizeof(ModelJoint) == 3 * sizeof(ModelWords));
    const auto jointBase = table.size();
    table.resize(jointBase + 3 * model.joints.size());
    if (!model.joints.empty())
        std::memcpy(table[jointBase].data(), model.joints.data(), model.joints.size() * sizeof(ModelJoint));
    table[3][3] = tableOffset();
    for (const auto &dof : model.dofs)
        table.push_back(dof.indices);

    const auto armature = tableOffset();
    table.resize(table.size() + (model.dofs.size() + 3u) / 4u);
    for (size_t dof = 0; dof < model.dofs.size(); ++dof)
        table[armature + dof / 4u][dof % 4u] = FloatWord(model.dofs[dof].armature);
    tableOffset();

    // An event factors at most two distinct reduced trees, one after another.
    // Both factors survive through friction; the composite inertia workspace can be reused.
    uint32_t largestFactor = 0, secondLargestFactor = 0, largestTree = 0;
    for (uint32_t root = 1; root < nb;) {
        const uint32_t treeSize = model.bodies[root].subtree[1];
        const uint32_t end = root + treeSize;
        if (std::any_of(motions.begin() + root, motions.begin() + end, isReduced)) {
            uint32_t words = 0;
            for (uint32_t row = root; row < end; ++row) {
                const auto &dofs = model.bodies[row].dofs;
                for (uint32_t k = 0; k < dofs[1]; ++k)
                    words += model.dofs[dofs[0] + k].indices[3];
            }
            largestTree = std::max(largestTree, treeSize);
            secondLargestFactor = std::max(secondLargestFactor, std::min(words, largestFactor));
            largestFactor = std::max(largestFactor, words);
        }
        root = end;
    }
    const uint32_t factorWords = largestFactor + secondLargestFactor;
    const uint64_t eventWords = factorWords + 10 * uint64_t{largestTree};
    const uint64_t stride = uint64_t{model.dimensions.state[0]} + 10 * uint64_t{model.dimensions.state[1]} + eventWords;
    if (stride > UINT32_MAX / b.worlds)
        throw std::length_error("inxphygpu CCD workspace exceeds the shader address space");
    table[4][0] = factorWords;
    table[4][1] = static_cast<uint32_t>(eventWords);
    angular = angular || std::any_of(model.bodies.begin() + 1, model.bodies.end(), [&](const auto &body) {
                  if (body.hierarchy[0] == 0 || body.subtree[1] != 1 || body.hierarchy[2] != 1 ||
                      model.joints[body.hierarchy[1]].indices[0] != static_cast<uint32_t>(ModelJointType::Hinge))
                      return false;
                  const auto &parent = model.bodies[body.hierarchy[0]];
                  return parent.hierarchy[0] == 0 && parent.dofs[1] == 0;
              });
    if (angular)
        table[0][3] |= INX_CCD_HAS_ANGULAR;
    SceneCcdSlots ccd{b.Shared("sceneCcdTable", table),
                      b.Zero("sceneCcdCoordinates", stride * b.worlds),
                      index.nodeCount,
                      index.refitSubtrees,
                      index.refitRoot,
                      impactCapacity,
                      angular};
    b.Add("scene_ccd", "capture_scene_ccd_coordinates", model.dimensions.state[0],
          {{10, ccd.table, R}, {11, positions, R}, {30, ccd.work, RW}});
    return ccd;
}

void AddSceneContinuousCollision(StepBuilder &b, const InxPhyGpuModel &model, const InxPhyGpuCollisionModel &collision,
                                 const GeometrySlots &geometry, const ContactSlots &contacts, uint32_t stepSizes,
                                 const SceneCcdSlots &ccd, uint32_t bodies, uint32_t start, uint32_t positions,
                                 uint32_t velocities, uint32_t previousAcceleration, uint32_t status,
                                 const BodyControlSlots &controls, uint32_t reportSlot)
{
    const auto nb = model.dimensions.state[2];
    const auto ng = model.dimensions.layout[0];
    const auto motion = b.Slot(16 * uint64_t{nb} * b.worlds);
    constexpr uint64_t workers = uint64_t{INX_CCD_LINEAR_GROUPS} * 64, records = 1360, edges = 512;
    const auto scratch = b.TransientScratch("sceneCcdPolytope", 4 * workers * records * b.worlds);
    const auto horizon = b.TransientScratch("sceneCcdHorizon", workers * edges * b.worlds);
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
              {{9, bodies, R}, {10, ccd.table, R}, {12, velocities, R}, {14, motion, RW}, {30, ccd.work, RW}}, true);

    const bool reduced = ccd.work != NoModelIndex;
    const uint64_t continuationRows = INX_CCD_STATE_ROWS(ccd.impactCapacity);
    const auto state = b.OverwrittenScratch("ccdRounds", 4 * continuationRows * b.worlds);
    const uint64_t roundRows = uint64_t{ccd.impactCapacity} / 2 + 1;
    const std::array<uint32_t, 2> grids{
        b.OverwrittenScratch("ccdRoundGrid", 4 * (roundRows + 2), BufferUsageFlags::Indirect),
        b.OverwrittenScratch("ccdRefitGrid", 4 * roundRows, BufferUsageFlags::Indirect)};
    auto gridInit = b.Dispatch("scene_ccd", "init_scene_ccd_rounds", 1,
                               {{10, ccd.table, R}, {34, grids[0], W, true}, {35, grids[1], W, true}});
    gridInit.groupCountY = 1;
    b.dispatches.push_back(std::move(gridInit));

    const bool reporting = reportSlot != NoModelIndex;
    std::vector<Use> init{{9, bodies, R},
                          {10, ccd.table, R},
                          {14, motion, R},
                          {17, geometry.geometries, R},
                          {19, contacts.pairRules, R},
                          {27, geometry.bounds, R},
                          {33, state, W, true},
                          {34, grids[0], RW}};
    if (reporting)
        init.push_back({15, reportSlot, W});
    b.dispatches.push_back(
        b.Bind("scene_ccd", reporting ? "init_scene_ccd_with_reports" : "init_scene_ccd", 1, init, true));

    if (ccd.refitSubtrees != 0) {
        const auto addRefit = [&](uint32_t first, uint32_t count, uint64_t gridRow, bool complete) {
            const ModelWords options{ng, first, nb, ccd.angular};
            const auto slot = b.Seed(first == 0 ? "ccdRefitSubtrees" : "ccdRefitRoot", 4, &options);
            auto refit = b.Dispatch("ray_bvh_refit", "refit_ccd_bvh", count,
                                    {{0, slot, R},
                                     {1, geometry.bounds, R},
                                     {2, ccd.table, R},
                                     {3, ccdBvhBounds, RW, complete},
                                     {5, geometry.geometries, R},
                                     {6, bodies, R},
                                     {7, motion, R}},
                                    true);
            refit.indirectArguments =
                ComputeWorkRange{grids[0], gridRow * sizeof(ModelWords), ComputeIndirectArguments::ByteSize};
            b.dispatches.push_back(std::move(refit));
        };
        addRefit(0, ccd.refitSubtrees, roundRows, !ccd.refitRoot);
        if (ccd.refitRoot)
            addRefit(ccd.refitSubtrees, 1, roundRows + 1, true);
    }

    std::vector<Use> search{{2, geometry.shapes, R},
                            {9, bodies, R},
                            {10, ccd.table, R},
                            {14, motion, R},
                            {17, geometry.geometries, R},
                            {19, contacts.pairRules, R},
                            {20, geometry.data, R},
                            {28, ccdBvhBounds, R},
                            {33, state, RW}};
    std::vector<Use> impact{
        {2, geometry.shapes, R},      {5, contacts.materials, R},  {9, bodies, R}, {10, ccd.table, R}, {14, motion, RW},
        {17, geometry.geometries, R}, {19, contacts.pairRules, R}, {33, state, RW}};
    // With no joint owners the rule header skips all state reads. Reuse the bound read-only table.
    const auto jointState = collision.hasJointSuppression ? b.sceneJointState : contacts.pairRules;
    search.push_back({26, jointState, R});
    impact.push_back({26, jointState, R});
    const auto bindCcdStage = [&b](const char *entry, std::vector<Use> &uses) {
        // Match the layout used by the shared startup pipelines.
        std::sort(uses.begin(), uses.end(),
                  [](const auto &left, const auto &right) { return left.binding < right.binding; });
        return b.Bind("scene_ccd", entry, 1, uses, true);
    };
    search.push_back({27, geometry.bounds, R});
    auto linearSearch = search;
    linearSearch.push_back({21, scratch, W});
    linearSearch.push_back({22, horizon, W});
    std::vector<ComputeWorkDispatch> roundPasses{bindCcdStage("search_scene_ccd", linearSearch)};
    if (ccd.angular) {
        roundPasses.push_back(bindCcdStage("search_scene_ccd_angular", search));
    }

    if (reduced) {
        roundPasses.push_back(b.Dispatch("scene_ccd", "advance_reduced_ccd", 1,
                                         {{9, bodies, R},
                                          {10, ccd.table, R},
                                          {14, motion, RW},
                                          {17, geometry.geometries, R},
                                          {30, ccd.work, RW},
                                          {33, state, RW}},
                                         true));
        const auto refresh = b.Dispatch(
            "scene_ccd", "refresh_reduced_ccd", 1,
            {{9, bodies, R}, {10, ccd.table, R}, {14, motion, RW}, {30, ccd.work, RW}, {33, state, R}}, true);
        impact.push_back({30, ccd.work, RW});
        const auto normal = bindCcdStage("prepare_reduced_ccd_axis", impact);
        const auto apply = b.Dispatch("scene_ccd", "apply_reduced_ccd_axis", 1,
                                      {{9, bodies, R},
                                       {10, ccd.table, R},
                                       {14, motion, RW},
                                       {17, geometry.geometries, R},
                                       {30, ccd.work, RW},
                                       {33, state, RW}},
                                      true);
        const auto friction = b.Dispatch("scene_ccd", "prepare_reduced_ccd_friction", 1,
                                         {{9, bodies, R},
                                          {10, ccd.table, R},
                                          {14, motion, R},
                                          {17, geometry.geometries, R},
                                          {30, ccd.work, RW},
                                          {33, state, RW}},
                                         true);
        const auto velocity = b.Dispatch("scene_ccd", "refresh_reduced_ccd_velocity", 1,
                                         {{9, bodies, R},
                                          {10, ccd.table, R},
                                          {14, motion, RW},
                                          {17, geometry.geometries, R},
                                          {30, ccd.work, R},
                                          {33, state, R}},
                                         true);
        roundPasses.insert(roundPasses.end(), {refresh, normal, apply, friction, apply, velocity});
    }

    std::vector<Use> finish;
    if (reduced)
        finish = {{9, bodies, R}, {10, ccd.table, R}, {14, motion, RW}, {17, geometry.geometries, R}, {33, state, RW}};
    else
        finish = std::move(impact);
    if (reporting)
        finish.push_back({15, reportSlot, W});
    finish.push_back({34, grids[1], RW});
    const auto finishName = reduced ? (reporting ? "finish_scene_ccd_with_reports" : "finish_scene_ccd")
                                    : (reporting ? "respond_free_scene_ccd_with_reports" : "respond_free_scene_ccd");
    const auto finishEven = bindCcdStage(finishName, finish);
    finish.back().slot = grids[0];
    const auto finishOdd = bindCcdStage(finishName, finish);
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
           {23, controls.activity, RW},
           {36, previousAcceleration, RW}});
    if (reduced)
        b.Add("scene_ccd", "publish_reduced_scene_ccd", model.dimensions.state[3],
              {{9, bodies, R},
               {10, ccd.table, R},
               {11, positions, RW},
               {12, velocities, RW},
               {14, motion, R},
               {23, controls.activity, RW},
               {30, ccd.work, R},
               {36, previousAcceleration, RW}});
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
            b.Seed("acceptedFixedSteps", uint64_t{b.worlds} + uint32_t(multiple), nullptr),
            b.Seed("bodyActivity", awake.size(), awake.data(), b.worlds * model.dimensions.state[2]),
            b.Zero("pendingWrenches", 6 * uint64_t{b.worlds} * model.dimensions.state[2])};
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
        std::vector<Use> bindings{{34, state, RW},
                                  {2, groups, RW},
                                  {5, work.applied, R},
                                  {27, dyn.motionModel, R},
                                  {28, dyn.bodyModel, R},
                                  {4, dyn.smoothAcceleration, RW},
                                  {22, dyn.previousAcceleration, RW},
                                  {40, dyn.smoothForce, RW}};
        if (compactContacts || jointCount != 0)
            bindings.insert(bindings.end(), {{29, work.control->fixedSteps, R}, {30, work.control->prescribed, R}});
        if (jointCount != 0)
            bindings.push_back({31, joints, R});
        if (b.sceneJointState != NoModelIndex)
            bindings.push_back({50, b.sceneJointState, R});
        if (compactContacts)
            bindings.insert(bindings.end(), {{3, dyn.velocities, R},
                                             {9, stream->records, R},
                                             {10, stream->counts, R},
                                             {11, settings, R},
                                             {12, topology, R},
                                             {42, work.gravity, R}});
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
            contactEdges.insert(contactEdges.end(), {{3, dyn.velocities, R},
                                                     {4, dyn.smoothAcceleration, R},
                                                     {9, stream->records, R},
                                                     {10, stream->counts, R},
                                                     {11, settings, R},
                                                     {12, topology, R},
                                                     {42, work.gravity, R},
                                                     {44, contactWork.offsets, R}});
            auto contacts = b.Bind("sleep", "link_scene_contact_wakes", 1, contactEdges);
            SetContactWorkGrid(contacts, contactWork, ContactWakeWork);
            b.dispatches.push_back(std::move(contacts));
        }
        if (jointCount != 0) {
            edges.push_back({31, joints, R});
            if (b.sceneJointState != NoModelIndex)
                edges.push_back({50, b.sceneJointState, R});
            b.dispatches.push_back(b.BindSelected("sleep",
                                                  b.sceneJointState != NoModelIndex ? "link_watched_scene_joint_wakes"
                                                                                    : "link_scene_joint_wakes",
                                                  jointCount, std::move(edges)));
        }
    }
    b.dispatches.push_back(b.BindSelected("sleep", "collect_scene_wakes", nb,
                                          {{34, state, R}, {2, groups, RW}, {27, dyn.motionModel, R}}));
    if (stream && work.gravity != NoModelIndex && contactWork.grids != NoModelIndex) {
        std::vector<Use> cone{{2, groups, RW},   {9, stream->records, R}, {10, stream->counts, R},
                              {11, settings, R}, {12, topology, R},       {27, dyn.motionModel, R},
                              {34, state, R},    {42, work.gravity, R},   {44, contactWork.offsets, R}};
        auto impact = b.Bind("sleep", "expand_tiled_impact_contact_wakes", 1, cone);
        SetContactWorkGrid(impact, contactWork, ContactWakeWork);
        b.dispatches.push_back(std::move(impact));
        for (uint32_t pass = 0; pass < 2; ++pass) {
            auto upward = b.Bind("sleep", "expand_tiled_upward_contact_wakes", 1, cone);
            SetContactWorkGrid(upward, contactWork, ContactWakeWork);
            b.dispatches.push_back(std::move(upward));
        }
    }
    b.dispatches.push_back(b.BindSelected("sleep", "resolve_scene_wakes", nb,
                                          {{34, state, RW},
                                           {2, groups, RW},
                                           {4, dyn.smoothAcceleration, RW},
                                           {22, dyn.previousAcceleration, RW},
                                           {27, dyn.motionModel, R},
                                           {28, dyn.bodyModel, R},
                                           {40, dyn.smoothForce, RW}}));
}

namespace
{

constexpr uint32_t CompactContactWakeBindings = 17;
constexpr uint32_t TiledContactRowBindings = 14;

struct ConstraintSolverConfig
{
    uint32_t nv = 0;
    uint32_t nb = 0;
    uint32_t ng = 0;
    uint32_t rows = 0;
    uint32_t columns = 0;
    uint32_t contacts = 0;
    uint32_t maxStorageBuffers = 0;
    uint32_t hardColumnCapacity = 0;
    uint32_t mergeLevels = 0;
    uint32_t rowPhase = 0;
    bool detectContacts = false;
    bool compactContactWake = false;
    bool singleTileContactRows = false;
    bool buildWithPrescribedMotion = false;
    bool tiledContactRows = false;
    bool rigidContactColumns = false;
    std::vector<uint32_t> lockedBodies;
    ModelWords worldDefaults{};
    uint32_t settings = NoModelIndex;
    uint32_t contactTopology = NoModelIndex;
    ContactWorkSlots contactWork{};
    uint32_t counters = NoModelIndex;
    uint32_t reservations = NoModelIndex;
    uint32_t rowStore = NoModelIndex;
    uint32_t jointRows = NoModelIndex;
    uint32_t columnStore = NoModelIndex;
    uint32_t constraintState = NoModelIndex;
    uint32_t acceleration = NoModelIndex;
    uint32_t status = NoModelIndex;
};

ConstraintSolverConfig BuildConstraintSolverConfig(StepBuilder &b, const InxPhyGpuModel &model,
                                                   const ContactSlots &stream, InxPhyGpuCollisionCapacity capacity,
                                                   const InxPhyGpuContactSolver &solver, float timestep,
                                                   const ContactDynamics &dyn, const rhi::DeviceLimits &deviceLimits,
                                                   const SceneWakeWork &wake, uint32_t sceneJoints,
                                                   SweptContactReports swept, uint32_t substeps, bool independentBodies)
{
    ConstraintSolverConfig cfg{};
    cfg.nv = model.dimensions.state[1];
    cfg.nb = model.dimensions.state[2];
    cfg.ng = model.dimensions.layout[0];
    cfg.maxStorageBuffers = deviceLimits.maxStorageBuffersPerStage;
    if (solver.rowsPerWorld == 0 || solver.columnsPerWorld == 0)
        throw std::invalid_argument("inxphygpu contact response requires nonzero solver limits");

    uint64_t rowCapacity = solver.rowsPerWorld + model.jointConstraints.size();
    uint64_t columnCapacity = solver.columnsPerWorld + model.jointConstraints.size() * 3ull;
    uint64_t lockedColumns = 0;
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
                lockedColumns += body.dofs[1];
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
    // A compact endpoint is stored exactly as a float in the column record.
    constexpr uint32_t maxRigidBlockCount = 1u << 24;
    constexpr uint32_t maxColumnsPerSpatialJoint = 32u * 12u;
    cfg.hardColumnCapacity = static_cast<uint32_t>(
        std::min(columnCapacity, maxColumnsPerSpatialJoint * uint64_t{sceneJointCount} + lockedColumns));
    const uint64_t compactRecords = (columnCapacity + 1) / 2 + cfg.contacts + cfg.hardColumnCapacity;
    cfg.rigidContactColumns =
        independentBodies && cfg.detectContacts && cfg.nv / 6u <= maxRigidBlockCount && compactRecords < columnCapacity;
    cfg.compactContactWake = wake.control && cfg.detectContacts && cfg.contacts <= 4 * ContactSortTileSize &&
                             cfg.nb <= 2 * CompactSceneActivityWidth && sceneJointCount <= CompactSceneActivityWidth &&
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
    constexpr uint32_t coulombFriction = 32u;
    constexpr uint32_t avbdSceneConstraints = 128u;
    constexpr uint32_t uncoupledProximitySleep = 256u;
    constexpr uint32_t rigidContactColumns = 512u;
    const uint32_t sceneContactFlags = ellipticCone | coulombFriction | avbdSceneConstraints |
                                       (model.jointConstraints.empty() ? uncoupledProximitySleep : 0u) |
                                       (cfg.rigidContactColumns ? rigidContactColumns : 0u);
    cfg.worldDefaults = {FloatWord(timestep), 0u, FloatWord(solver.penetrationSlop), 0u};
    std::vector<ModelWords> config(b.worlds + 5, cfg.worldDefaults);
    config[0] = {cfg.ng, cfg.contacts, cfg.rows, cfg.columns};
    config[1] = {cfg.nb, cfg.nv, b.worlds, sceneContactFlags};
    config[b.worlds + 2] = {swept.capacity, capacity.candidatesPerWorld, cfg.rowPhase,
                            FloatWord(solver.maxPenetrationRecovery)};
    const uint32_t jointHistorySlots = 32u * sceneJointCount + (cfg.lockedBodies.empty() ? 0u : 6u * cfg.nb);
    config[b.worlds + 3] = {FloatWord(solver.maxDepenetrationVelocity), sceneJointCount, jointHistorySlots, substeps};
    const float quietBufferTime = wake.control && wake.sleep.quietTime > 0.0f ? 0.25f * wake.sleep.quietTime : 0.0f;
    const float quietBufferSpeed =
        wake.control && wake.sleep.pointVelocity > 0.0f ? 0.5f * wake.sleep.pointVelocity : 0.0f;
    config[b.worlds + 4] = {cfg.hardColumnCapacity, FloatWord(quietBufferTime), FloatWord(quietBufferSpeed), 0u};
    cfg.settings = b.Shared("constraintSettings", config);

    std::vector<ModelWords> topology(uint64_t{cfg.ng} + cfg.nb);
    for (uint32_t geom = 0; geom < cfg.ng; ++geom) {
        const auto body = model.geometries[geom].indices[0];
        topology[geom][0] = body;
        // A valid packed triangle ID can also have all bits set.
        topology[geom][2] = model.geometries[geom].indices[1] == TriangleMesh ? 1u : 0u;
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
        if (lastDof != NoModelIndex) {
            const float effectiveMass = record.inertiaMass[3] > 1e-6f
                                            ? record.inertiaMass[3]
                                            : std::max(1e-3f, model.bodies[record.subtree[0]].subtreeMass[0]);
            weight = FloatWord(1.0f / effectiveMass);
        }
        topology[cfg.ng + body] = {lastDof, record.subtree[0], weight, record.subtree[1]};
    }
    cfg.contactTopology =
        b.worldBodiesVary
            ? b.BindWorldTable("contactTopology", topology,
                               [&](uint32_t world) {
                                   const auto &bodies = b.WorldParameters(world).bodies;
                                   auto rows = topology;
                                   for (uint32_t body = 1; body < cfg.nb; ++body) {
                                       const auto &record = bodies[body];
                                       auto &row = rows[cfg.ng + body];
                                       if (row[0] == NoModelIndex)
                                           continue;
                                       const float mass =
                                           record.inertiaMass[3] > 1e-6f
                                               ? record.inertiaMass[3]
                                               : std::max(1e-3f, bodies[record.subtree[0]].subtreeMass[0]);
                                       row[2] = FloatWord(1.0f / mass);
                                   }
                                   return rows;
                               })
            : b.Shared("contactTopology", topology);

    return cfg;
}

void AppendContactRowBuilder(StepBuilder &b, const InxPhyGpuModel &model, const ContactSlots &stream,
                             const ContactDynamics &dyn, const SceneWakeWork &wake, uint32_t sceneJoints,
                             ConstraintSolverConfig &cfg)
{
    const auto across = [count = b.worlds](uint64_t words) { return words * count; };
    if (cfg.detectContacts && (!cfg.singleTileContactRows || !cfg.compactContactWake)) {
        const auto phases = ContactMergeWork + cfg.mergeLevels + cfg.tiledContactRows;
        cfg.contactWork = {b.OverwrittenScratch("contactOffsets", uint64_t{phases} * (uint64_t{b.worlds} + 1)),
                           b.OverwrittenScratch("contactGrids", 4 * uint64_t{phases}, BufferUsageFlags::Indirect)};
        b.dispatches.push_back(b.Dispatch("contact_constraints", "plan_contact_work", phases,
                                          {{0, cfg.settings, R},
                                           {2, stream.counts, R},
                                           {44, cfg.contactWork.offsets, W, true},
                                           {43, cfg.contactWork.grids, W, true}},
                                          true));
        b.dispatches.back().groupCountY = 1;
    }
    if (wake.control)
        AddSceneWakeWork(b, model, dyn, wake, cfg.detectContacts ? &stream : nullptr, cfg.contactWork, cfg.settings,
                         cfg.contactTopology, sceneJoints, cfg.compactContactWake);

    cfg.counters =
        cfg.detectContacts && wake.control ? b.AdmittedScratch("constraintCounts", across(2)) : b.Slot(across(2));
    cfg.rowStore = b.TransientScratch("constraintRows", across(12 * uint64_t{cfg.rows}));
    cfg.jointRows = b.sceneJointState != NoModelIndex
                        ? b.Zero("sceneJointRowCapture", across(4 * (1 + 2 * 12) * uint64_t{b.sceneJointCount}))
                        : NoModelIndex;
    const auto columnRecords =
        cfg.rigidContactColumns ? (uint64_t{cfg.columns} + 1) / 2 + cfg.contacts + cfg.hardColumnCapacity : cfg.columns;
    cfg.columnStore = b.TransientScratch("constraintColumns", across(2 * columnRecords));
    cfg.constraintState = b.ReusableZero("constraintSolveState", across(6 * uint64_t{cfg.rows}));
    cfg.acceleration = b.Zero("contactAcceleration", across(cfg.nv));

    if (!cfg.detectContacts) {
        auto dispatch = b.Dispatch("contact_constraints", "reset_constraint_rows", b.worlds,
                                   {{0, cfg.settings, R}, {5, cfg.counters, W, true}});
        dispatch.groupCountY = 1;
        LinearGrid(dispatch);
        b.dispatches.push_back(std::move(dispatch));
        return;
    }

    cfg.reservations = b.TransientScratch("contactReservations", across(4 * uint64_t{cfg.contacts}));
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
               {20, order = b.TransientScratch("contactOrder", across(4ull * uint64_t{cfg.contacts} * 2ull)), W},
               {25, wake.control->activity, R},
               {44, cfg.contactWork.offsets, R},
               {46, activeCounts, RW}});
        SetContactWorkGrid(b.dispatches.back(), cfg.contactWork, ContactWakeWork);
        const auto phases = ContactMergeWork + cfg.mergeLevels + cfg.tiledContactRows;
        const std::array<Use, 4> filteredPlan{{{0, cfg.settings, R},
                                               {2, activeCounts, R},
                                               {44, cfg.contactWork.offsets, RW},
                                               {43, cfg.contactWork.grids, RW}}};
        b.dispatches.push_back(b.Bind("contact_constraints", "plan_filtered_contact_work", phases, filteredPlan, true));
        b.dispatches.back().groupCountY = 1;
    }
    if (!cfg.singleTileContactRows) {
        if (order == NoModelIndex)
            order = b.TransientScratch("contactOrder",
                                       across(4ull * uint64_t{cfg.contacts} * (cfg.mergeLevels != 0 ? 2ull : 1ull)));
        std::vector<Use> sortUses{{0, cfg.settings, R},
                                  {2, activeCounts, R},
                                  {20, order, filterActiveSceneContacts ? RW : W},
                                  {44, cfg.contactWork.offsets, R}};
        if (!filterActiveSceneContacts)
            sortUses.push_back({1, stream.records, R});
        b.dispatches.push_back(b.Bind("contact_constraints",
                                      filterActiveSceneContacts ? "sort_filtered_contact_tiles" : "sort_contact_tiles",
                                      1, sortUses));
        SetContactWorkGrid(b.dispatches.back(), cfg.contactWork, ContactSortWork);
        for (uint32_t level = 0; level < cfg.mergeLevels; ++level) {
            const auto merge = b.Seed("contactMerge" + std::to_string(level), 1, &level);
            b.Add("contact_constraints", "merge_contact_tiles", 1,
                  {{0, cfg.settings, R},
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
        const auto prefixes =
            b.TransientScratch("contactRowPrefixes", across(2ull * ((cfg.contacts - 1) / tileWidth + 1)));
        const std::vector<Use> common{{0, cfg.settings, R},
                                      {1, stream.records, R},
                                      {2, activeCounts, R},
                                      {3, cfg.contactTopology, R},
                                      {4, dyn.dofs, R},
                                      {20, order, R},
                                      {44, cfg.contactWork.offsets, R}};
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
        reserve.insert(reserve.end(), {{26, stream.rowGrid, RW}, {27, stream.rowTileCount, RW}, {28, rowTiles, W}});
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
        std::vector<Use> buildRows{{0, cfg.settings, R},         {1, stream.records, R}, {2, stream.counts, R},
                                   {3, cfg.contactTopology, R},  {4, dyn.dofs, R},       {6, cfg.reservations, R},
                                   {27, stream.rowTileCount, R}, {28, rowTiles, R}};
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
        b.Add("joint_constraints", "emit_joint_constraint_rows", candidateCount,
              {{0, cfg.settings, R},
               {1, dimsSlot, R},
               {2, jcSlot, R},
               {3, dyn.joints, R},
               {5, cfg.counters, RW},
               {7, cfg.rowStore, W},
               {8, cfg.columnStore, W},
               {9, dyn.positions, R},
               {10, dyn.velocities, R}});
    }

    if (!model.sceneJoints.empty()) {
        const auto jointCount = model.sceneJoints[0][0];
        const auto sixCount = model.sceneJoints[0][2];
        if (dyn.prescribedMotion != NoModelIndex) {
            const uint32_t kinematicCount = model.dimensions.layout[1];
            std::vector<ModelWords> prescribedBodies(1);
            for (uint32_t bodyIndex = 0; bodyIndex < cfg.nb; ++bodyIndex) {
                const auto &body = model.bodies[bodyIndex];
                const uint32_t row = body.dofs[2] ? kinematicCount + body.dofs[2] - 1u : body.hierarchy[3];
                if (row != NoModelIndex)
                    prescribedBodies.push_back({bodyIndex, row, body.subtree[0], 0u});
            }
            const auto count = static_cast<uint32_t>(prescribedBodies.size() - 1);
            if (count != 0) {
                // Batched worlds share the body, motion-row and subtree topology.
                prescribedBodies.front() = {cfg.nb, kinematicCount + model.bodies.front().dofs[3], count, 0u};
                const auto binding = b.Shared("scenePrescribedVelocityBodies", prescribedBodies);
                b.AddAdmitted("spatial_constraints", "write_scene_prescribed_velocities", count,
                              {{4, dyn.subtreeCom, R},
                               {13, dyn.prescribedMotion, R},
                               {14, dyn.fixedSteps, R},
                               {15, dyn.bodyVelocity, W},
                               {26, binding, R}});
            }
        }
        const auto addJoints = [&](std::string_view entry, uint32_t count) {
            if (count == 0)
                return;
            std::vector<Use> bindings{{0, cfg.settings, R},    {1, sceneJoints, R},     {3, dyn.bodyPose, R},
                                      {4, dyn.subtreeCom, R},  {5, cfg.counters, RW},   {6, dyn.centeredDof, R},
                                      {7, cfg.rowStore, W},    {8, cfg.columnStore, W}, {10, dyn.bodyVelocity, R},
                                      {11, dyn.velocities, R}, {17, jointParameters, R}};
            if (wake.control)
                bindings.insert(bindings.end(), {{12, dyn.bodyModel, R}, {18, wake.control->activity, R}});
            if (b.sceneJointState != NoModelIndex)
                bindings.insert(bindings.end(), {{50, b.sceneJointState, R}, {51, cfg.jointRows, W}});
            b.dispatches.push_back(wake.control ? b.BindAdmitted("spatial_constraints", entry, count, bindings)
                                                : b.Bind("spatial_constraints", entry, count, bindings));
        };
        addJoints(b.sceneJointState != NoModelIndex
                      ? "emit_watched_scene_joint_rows"
                      : (wake.control ? "emit_controlled_scene_joint_rows" : "emit_scene_joint_rows"),
                  jointCount - sixCount);
        addJoints(b.sceneJointState != NoModelIndex
                      ? "emit_watched_scene_six_dof_rows"
                      : (wake.control ? "emit_controlled_scene_six_dof_rows" : "emit_scene_six_dof_rows"),
                  sixCount);
    }
    if (!cfg.lockedBodies.empty()) {
        const auto bodyRows = b.Shared("sceneLockedBodies", cfg.lockedBodies);
        std::vector<Use> bindings{{0, cfg.settings, R},      {3, dyn.bodyPose, R},   {5, cfg.counters, RW},
                                  {6, dyn.centeredDof, R},   {7, cfg.rowStore, W},   {8, cfg.columnStore, W},
                                  {10, dyn.bodyVelocity, R}, {12, dyn.bodyModel, R}, {22, bodyRows, R}};
        if (wake.control)
            bindings.push_back({18, wake.control->activity, R});
        const auto *entry = wake.control ? "emit_controlled_scene_axis_locks" : "emit_scene_axis_locks";
        const auto count = static_cast<uint32_t>(cfg.lockedBodies.size());
        b.dispatches.push_back(wake.control ? b.BindAdmitted("spatial_constraints", entry, count, bindings)
                                            : b.Bind("spatial_constraints", entry, count, bindings));
    }
}

uint32_t StationaryReportWordsPerWorld(const ConstraintSolverConfig &cfg, const SceneWakeWork &wake,
                                       bool contactReports, uint32_t substeps) noexcept
{
    if (!contactReports || !cfg.detectContacts || !wake.control || substeps != 1u || cfg.nb == 0u)
        return 0u;
    const uint32_t words = (cfg.nb + 31u) / 32u;
    return words <= 0xFFFFu ? words : 0u;
}

void AppendContactReportCapture(StepBuilder &b, const InxPhyGpuModel &model, const ContactSlots &stream,
                                const ContactDynamics &dyn, const SceneWakeWork &wake, bool contactReports,
                                uint32_t substeps, SweptContactReports swept, const ConstraintSolverConfig &cfg,
                                ContactResponse &response)
{
    if (b.sceneJointState != NoModelIndex) {
        const ModelWords layout{b.sceneJointCount, cfg.rows, b.worlds, substeps};
        const auto config = b.Seed("sceneJointReactionLayout", 4, &layout, 1, BufferUsageFlags::Uniform);
        response.captureJointReactions =
            b.BindAdmitted("scene_joint_reactions", "capture_scene_joint_reactions", b.sceneJointCount,
                           {{1, cfg.constraintState, R},
                            {2, cfg.status, R},
                            {3, dyn.fixedSteps, R},
                            {6, config, R},
                            {50, b.sceneJointState, RW},
                            {51, cfg.jointRows, R},
                            {53, b.sceneJointWatch, R},
                            {54, b.sceneJointReaction, RW}});
    }
    if (!contactReports || !cfg.detectContacts)
        return;

    const auto across = [count = b.worlds](uint64_t words) { return words * count; };
    const bool multiple = substeps > 1;
    const uint32_t stationaryWords = StationaryReportWordsPerWorld(cfg, wake, contactReports, substeps);
    const auto reportCapacity = uint64_t{cfg.contacts} + swept.capacity;
    const auto output =
        b.TransientScratch("contactReports", across(24 * reportCapacity * substeps), BufferUsageFlags::TransferSource);
    const uint32_t filterWordsPerWorld = 1u + std::max(1u, (model.dimensions.layout[0] + 15u) / 16u);
    std::vector<uint32_t> defaultFilter(filterWordsPerWorld, 0xFFFFFFFFu);
    defaultFilter[0] = 0u;
    const auto filter = b.Seed("contactReportFilter", filterWordsPerWorld, defaultFilter.data(), b.worlds);
    const auto inlineOutput = b.TransientScratch("inlineContactReports", 24ull * InlineContactReportCapacity,
                                                 BufferUsageFlags::TransferSource);
    response.reportRecords = output;
    response.reportCapacity = static_cast<uint32_t>(reportCapacity);
    response.reportFilter = filter;
    response.inlineReportRecords = inlineOutput;
    response.reportFilterWordsPerWorld = filterWordsPerWorld;
    response.reportStationaryWordsPerWorld = stationaryWords;
    const bool prescribed = dyn.prescribedMotion != NoModelIndex;
    std::vector<Use> uses{{0, cfg.settings, R},     {1, stream.records, R},
                          {2, stream.counts, R},    {3, cfg.contactTopology, R},
                          {4, cfg.reservations, R}, {5, cfg.constraintState, R},
                          {6, dyn.bodyVelocity, R}, {7, dyn.subtreeCom, R},
                          {8, cfg.status, RW},      {9, output, RW},
                          {14, filter, R},          {15, inlineOutput, RW}};
    if (prescribed) {
        uses.push_back({11, dyn.prescribedMotion, R});
        uses.push_back({12, dyn.fixedSteps, R});
    }
    const auto *entry = prescribed ? "capture_controlled_contact_reports" : "capture_contact_reports";
    response.clearReports.reserve(substeps);
    response.capture.reserve(substeps);
    if (swept.capacity != 0)
        response.appendSweptReports.reserve(substeps);
    const uint32_t packedSubstepWords = (substeps & 0xFFFFu) | (stationaryWords << 16u);
    for (uint32_t substep = 0; substep < substeps; ++substep) {
        const ModelWords dispatch{b.worlds, substep, multiple ? 1u : 0u, packedSubstepWords};
        const auto slot =
            b.Seed("contactReportDispatch" + std::to_string(substep), 4, &dispatch, 1, BufferUsageFlags::Uniform);
        ComputeWorkDispatch clearPass;
        if (stationaryWords != 0u && substep == 0u) {
            clearPass = b.Dispatch("contact_reports", "clear_contact_report_counts_stationary",
                                   std::max(b.worlds, b.worlds * stationaryWords),
                                   {{0, cfg.settings, R},
                                    {3, cfg.contactTopology, R},
                                    {8, cfg.status, RW},
                                    {10, slot, R},
                                    {12, dyn.fixedSteps, R},
                                    {16, wake.control->activity, R}});
        } else {
            clearPass = b.Dispatch("contact_reports", "clear_contact_report_counts", b.worlds,
                                   {{8, cfg.status, RW}, {10, slot, R}});
        }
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

AvbdHistoryPublication PrepareAvbdHistory(StepBuilder &b, const InxPhyGpuModel &model,
                                          const ConstraintSolverConfig &cfg, const ContactDynamics &dyn,
                                          uint32_t accepted, uint32_t records, uint32_t states, uint32_t frames,
                                          uint32_t motion, ComputeWorkRange rowGrid, uint32_t substeps,
                                          bool independentBodies)
{
    const auto jointSlots = (model.sceneJoints.empty() ? 0ull : 32ull * model.sceneJoints.front()[0]) +
                            (cfg.lockedBodies.empty() ? 0ull : 6ull * cfg.nb);
    const auto stride = 1ull + cfg.rows + uint64_t{AvbdHistoryRecordWords + AvbdHistoryAnchorWords} * cfg.contacts +
                        (jointSlots ? 1ull + 3ull * jointSlots : 0ull) + 2ull * cfg.ng;
    const auto committed = b.Zero("avbdContactHistory", b.worlds * stride,
                                  BufferUsageFlags::TransferSource | BufferUsageFlags::TransferDestination);
    const bool multiple = substeps > 1;
    const auto working = multiple ? b.Zero("avbdSubstepHistory", b.worlds * (stride + 1ull)) : committed;
    // A joint-only step has no narrowphase pass to produce geometry frames.
    const auto contactFrames = cfg.detectContacts ? frames : b.Seed("emptyContactFrame", 16, nullptr);
    AvbdHistoryPublication result;
    result.acceptedRows = accepted;
    std::vector<Use> rows{{0, cfg.settings, R}, {1, accepted, R}, {2, cfg.rowStore, R}, {5, records, R},
                          {6, states, RW},      {7, working, RW}, {8, contactFrames, R}};
    std::vector<Use> header{{0, cfg.settings, R}, {1, accepted, R}, {7, working, RW}};
    if (multiple) {
        rows.push_back({14, committed, R});
        header.push_back({14, committed, RW});
        result.begin = b.Dispatch("contact_avbd_dual", "avbd_begin_history", 1,
                                  {{0, cfg.settings, R}, {7, working, RW}, {FixedWorldBinding, b.worldSelection, R}});
    }
    auto warmUses = rows;
    warmUses.push_back({3, cfg.columnStore, R});
    warmUses.push_back({9, motion, R});
    const bool quasiWarm = dyn.smoothAcceleration != NoModelIndex && dyn.previousAcceleration != NoModelIndex &&
                           cfg.maxStorageBuffers >= warmUses.size() + 2u;
    const char *warmEntry = multiple ? "avbd_warm_substep_contacts" : "avbd_warm_contacts";
    if (quasiWarm) {
        warmUses.push_back({17, dyn.smoothAcceleration, R});
        warmUses.push_back({18, dyn.previousAcceleration, R});
        warmEntry = independentBodies
                        ? (multiple ? "avbd_warm_independent_substep_contacts" : "avbd_warm_independent_contacts")
                        : (multiple ? "avbd_warm_reduced_substep_contacts" : "avbd_warm_reduced_contacts");
    }
    auto warm = b.Bind("contact_avbd_dual", warmEntry, 1, warmUses);
    warm.indirectArguments = rowGrid;
    b.dispatches.push_back(std::move(warm));
    if (cfg.detectContacts) {
        std::vector<Use> rebase{
            {0, cfg.settings, R}, {1, accepted, R},         {4, dyn.velocities, R}, {5, records, R},
            {6, states, RW},      {7, working, R},          {8, contactFrames, R},  {25, cfg.contactTopology, R},
            {26, dyn.dofs, R},    {27, dyn.centeredDof, R}, {30, cfg.rowStore, RW}, {31, cfg.columnStore, RW}};
        const bool prescribed = cfg.buildWithPrescribedMotion;
        if (prescribed)
            rebase.insert(rebase.end(), {{28, dyn.prescribedMotion, R}, {29, dyn.fixedSteps, R}});
        auto pass = b.Bind("contact_avbd_dual", prescribed ? "avbd_rebase_prescribed_friction" : "avbd_rebase_friction",
                           1, rebase);
        pass.indirectArguments = rowGrid;
        b.dispatches.push_back(std::move(pass));
    }
    rows[4].access = R;
    if (multiple)
        rows.back().access = RW;
    result.rows =
        b.Bind("contact_avbd_dual", multiple ? "avbd_publish_substep_history" : "avbd_publish_history", 1, rows);
    result.rows.indirectArguments = rowGrid;
    result.header = b.Bind("contact_avbd_dual",
                           multiple ? "avbd_publish_substep_history_header" : "avbd_publish_history_header", 1, header);
    return result;
}

ContactResponse AppendReducedAvbdSolver(StepBuilder &b, const InxPhyGpuModel &model, const ContactSlots &stream,
                                        const ContactDynamics &dyn, const SceneWakeWork &wake,
                                        ConstraintSolverConfig &cfg, uint32_t factors, uint32_t inverse,
                                        bool contactReports, uint32_t substeps, SweptContactReports swept)
{
    const auto across = [&](uint64_t words) { return words * b.worlds; };
    const auto motion = b.Zero("avbdReducedDisplacement", across(2ull * cfg.nv));
    const auto states = b.Zero("avbdReducedRows", across(4ull * cfg.rows));
    const uint32_t stationaryWords = StationaryReportWordsPerWorld(cfg, wake, contactReports, substeps);
    cfg.status = b.Zero("fixedStepStatus",
                        across(1ull + (contactReports ? substeps + stationaryWords : 0)) + uint32_t(contactReports),
                        contactReports ? BufferUsageFlags::TransferSource : BufferUsageFlags::None);
    AvbdReducedInputs input;
    input.settings = cfg.settings;
    input.rows = cfg.rowStore;
    input.columns = cfg.columnStore;
    input.counts = cfg.counters;
    input.candidateCounts = stream.candidateCounts;
    input.contactCounts = stream.counts;
    input.narrowphaseStatus = stream.narrowphaseStatus;
    input.mass = dyn.mass;
    input.factors = factors;
    input.inverseDiagonal = inverse;
    input.motion = motion;
    input.rowState = states;
    input.velocity = dyn.velocities;
    input.smoothAcceleration = dyn.smoothAcceleration;
    input.acceleration = cfg.acceleration;
    input.stepStatus = cfg.status;
    input.worldSelection = b.worldSelection;
    input.columnCapacity = cfg.columns;
    input.rowCapacity = cfg.rows;
    const auto work = PrepareAvbdReducedWork(b, model, input);
    AppendAvbdReducedBegin(b, work);
    AppendAvbdReducedPreparePenalties(b, work);
    const auto rows = [&](const char *entry, std::initializer_list<Use> bindings) {
        auto pass = b.Dispatch("contact_avbd_dual", entry, 1, bindings);
        pass.indirectArguments = ComputeWorkRange{work.rowDispatch, 0, ComputeIndirectArguments::ByteSize};
        return pass;
    };
    b.dispatches.push_back(rows("avbd_setup_reduced_rows", {{0, cfg.settings, R},
                                                            {1, work.acceptedRows, R},
                                                            {2, cfg.rowStore, R},
                                                            {3, cfg.columnStore, R},
                                                            {4, dyn.velocities, R},
                                                            {5, stream.records, R},
                                                            {6, states, W},
                                                            {13, work.penalties, R}}));
    auto history =
        PrepareAvbdHistory(b, model, cfg, dyn, work.acceptedRows, stream.records, states, dyn.geometryFrames, motion,
                           {work.rowDispatch, 0, ComputeIndirectArguments::ByteSize}, substeps, false);
    for (uint32_t iteration = 0; iteration < InxPhyGpuContactSolver::IterationCount; ++iteration) {
        AppendAvbdReducedPrimalSweep(b, work);
        b.dispatches.push_back(rows("avbd_update_dual", {{0, cfg.settings, R},
                                                         {1, work.acceptedRows, R},
                                                         {2, cfg.rowStore, R},
                                                         {3, cfg.columnStore, R},
                                                         {6, states, RW},
                                                         {9, motion, R}}));
    }
    AppendAvbdReducedFinish(b, work);
    b.dispatches.push_back(rows("avbd_publish_reactions", {{0, cfg.settings, R},
                                                           {1, work.acceptedRows, R},
                                                           {2, cfg.rowStore, R},
                                                           {3, cfg.columnStore, R},
                                                           {6, states, R},
                                                           {9, motion, R},
                                                           {10, cfg.constraintState, W},
                                                           {12, cfg.acceleration, R}}));
    ContactResponse response{cfg.acceleration,  cfg.status, cfg.contactTopology, NoModelIndex, {}, cfg.settings,
                             cfg.worldDefaults, {}};
    response.historyPublication = std::move(history);
    response.contactWakeWork = cfg.contactWork;
    response.detectContacts = cfg.detectContacts;
    response.constraintSources.fill(NoModelIndex);
    const uint32_t sources[]{
        cfg.settings,        cfg.counters,   cfg.rowStore, cfg.columnStore,
        cfg.constraintState, stream.records, dyn.mass,     b.Shared("massAdjacency", model.massAdjacency)};
    std::copy(std::begin(sources), std::end(sources), response.constraintSources.begin());
    response.constraintRows = cfg.rows;
    response.constraintColumns = cfg.columns;
    AppendContactReportCapture(b, model, stream, dyn, wake, contactReports, substeps, swept, cfg, response);
    return response;
}

ContactResponse AppendAvbdSolver(StepBuilder &b, const InxPhyGpuModel &model, const ContactSlots &stream,
                                 const ContactDynamics &dyn, const SceneWakeWork &wake, ConstraintSolverConfig &cfg,
                                 bool contactReports, uint32_t factors, uint32_t substeps, SweptContactReports swept)
{
    constexpr uint32_t colors = 13; // Twelve colors and an overflow range of independent components.
    constexpr uint32_t maxSharedColorBlocks = 8192;
    constexpr uint32_t rowGrid = colors;
    constexpr uint32_t countGrid = rowGrid + 1;
    const auto across = [&](uint64_t words) { return words * b.worlds; };
    const auto blocks = cfg.nv / 6u;
    const bool hasSceneJoints = !model.sceneJoints.empty() && model.sceneJoints.front()[0] != 0u;
    const bool stabilizePose = dyn.sceneMotion != NoModelIndex && (cfg.detectContacts || hasSceneJoints);
    // Breaking one assembly can change the number of bodies every step. Round
    // only the backing storage of a single world, keeping the graph offsets,
    // dispatch counts and the full initialization clear unchanged.
    auto graphWords = across(4ull * (1 + colors + 2ull * blocks + 2ull * cfg.rows));
    if (b.worlds == 1) {
        constexpr uint64_t pageWords = 4096 / sizeof(uint32_t);
        const auto padded = (graphWords + pageWords - 1) / pageWords * pageWords;
        // Stay within the storage range already required by constraintRows.
        if (padded <= 12ull * cfg.rows && padded <= UINT32_MAX)
            graphWords = padded;
    }
    const auto graph = b.ReusableZero("avbdGraph", graphWords);
    const auto primalReject = b.OverwrittenScratch("primalReject", b.worlds);
    const auto grids = b.ReusableZero("avbdDispatch", 4u * (countGrid + 1u), BufferUsageFlags::Indirect);
    const auto motion = b.Zero("avbdDisplacement", across(2ull * cfg.nv));
    const auto velMotion = b.Zero("avbdVelocityDisplacement", across(cfg.nv));
    const auto states = b.TransientScratch("avbdRows", across(4ull * cfg.rows));
    const auto denseBlocks = b.TransientScratch("avbdDenseBlocks", across(4ull * cfg.rows));
    const auto denseJacobians = b.TransientScratch("avbdDenseJacobians", across(12ull * cfg.rows));
    const auto dualLeaders = b.TransientScratch("avbdDualLeaders", across(4ull * cfg.rows));
    // The final dual update retires the leaders before projection writes its rows.
    const auto positionRows = dualLeaders;
    const auto dualLeaderCounts = b.OverwrittenScratch("leaderCounts", b.worlds);
    const auto dualLeaderGrid = b.OverwrittenScratch("leaderGrid", 4u, BufferUsageFlags::Indirect);
    const auto accepted = b.OverwrittenScratch("avbdAccepted", b.worlds);
    const uint32_t stationaryWords = StationaryReportWordsPerWorld(cfg, wake, contactReports, substeps);
    cfg.status = b.Zero("fixedStepStatus",
                        across(1ull + (contactReports ? substeps + stationaryWords : 0)) + uint32_t(contactReports),
                        contactReports ? BufferUsageFlags::TransferSource : BufferUsageFlags::None);
    const auto graphPass = [&](const char *entry, uint32_t jobs, std::initializer_list<Use> uses) {
        auto pass = b.Dispatch("contact_avbd_graph", entry, jobs, uses);
        pass.groupCountZ = (pass.groupCountX - 1u) / 65535u + 1u;
        pass.groupCountX = std::min(pass.groupCountX, 65535u);
        return pass;
    };
    const auto graphWorlds = [&](const char *entry, std::initializer_list<Use> uses) {
        auto pass = b.Dispatch("contact_avbd_graph", entry, b.worlds, uses, true);
        pass.groupCountY = 1;
        return pass;
    };
    b.dispatches.push_back(graphPass("clear_avbd_graph", std::max(blocks, colors + 1u),
                                     {{0, cfg.settings, R},
                                      {2, cfg.counters, RW},
                                      {7, graph, RW},
                                      {8, grids, RW},
                                      {9, primalReject, W, true},
                                      {FixedWorldBinding, b.worldSelection, R}}));
    const auto graphRows = [&](const char *entry, uint32_t grid, std::initializer_list<Use> uses) {
        auto pass = graphPass(entry, 1, uses);
        pass.indirectArguments =
            ComputeWorkRange{grids, uint64_t{grid} * sizeof(ModelWords), ComputeIndirectArguments::ByteSize};
        b.dispatches.push_back(std::move(pass));
    };
    graphRows(
        "count_avbd_incidence", countGrid,
        {{0, cfg.settings, R}, {2, cfg.counters, RW}, {3, cfg.rowStore, R}, {4, cfg.columnStore, R}, {7, graph, RW}});
    b.dispatches.push_back(graphWorlds("scan_avbd_incidence",
                                       {{0, cfg.settings, R}, {2, cfg.counters, RW}, {7, graph, RW}, {8, grids, RW}}));
    graphRows("scatter_avbd_incidence", rowGrid, {{0, cfg.settings, R}, {2, cfg.counters, RW}, {7, graph, RW}});
    const std::initializer_list<Use> bodyGraph{{0, cfg.settings, R}, {7, graph, RW}};
    const std::initializer_list<Use> sortUses{{0, cfg.settings, R}, {5, dyn.mass, R}, {7, graph, RW}};
    b.dispatches.push_back(graphPass("sort_avbd_incidence", blocks, sortUses));
    if (blocks <= maxSharedColorBlocks) {
        // Four bodies per packed word, at least 256 lanes on every target.
        // Omit the unused per-lane arrays and unrolled rounds for small graphs.
        constexpr uint32_t singleTileBlocks = 4 * 256;
        const auto *entry =
            blocks <= singleTileBlocks ? "color_and_pack_avbd_single_tile" : "color_and_pack_avbd_single_world";
        b.dispatches.push_back(graphWorlds(entry, {{0, cfg.settings, R}, {7, graph, RW}, {8, grids, RW}}));
    } else {
        const auto colorToW = graphPass("color_avbd_to_w", blocks, bodyGraph);
        const auto colorToZ = graphPass("color_avbd_to_z", blocks, bodyGraph);
        // Sixteen rounds leave the final colors in the z field read by pack.
        for (uint32_t round = 0; round < 16; round += 2) {
            b.dispatches.push_back(colorToW);
            b.dispatches.push_back(colorToZ);
        }
        b.dispatches.push_back(graphWorlds("pack_avbd_graph", {{0, cfg.settings, R}, {7, graph, RW}, {8, grids, RW}}));
    }
    std::vector<Use> checkBindings{{0, cfg.settings, R},
                                   {1, cfg.counters, R},
                                   {2, graph, R},
                                   {3, stream.narrowphaseStatus, R},
                                   {4, stream.candidateCounts, R},
                                   {5, stream.counts, R},
                                   {6, cfg.status, RW},
                                   {7, accepted, W, true},
                                   {8, primalReject, R}};
    checkBindings.push_back({9, dualLeaderCounts, W, true});
    b.dispatches.push_back(b.Bind("contact_avbd_status", "avbd_begin_step", 1, checkBindings));
    checkBindings.pop_back();
    if (dyn.sceneMotion != NoModelIndex)
        b.Add("euler", "seed_avbd_scene_displacement", blocks,
              {{1, dyn.joints, R},
               {3, dyn.smoothAcceleration, R},
               {4, dyn.velocities, R},
               {5, dyn.positions, R},
               {17, dyn.bodyModel, R},
               {21, cfg.settings, R},
               {26, motion, W},
               {27, graph, R},
               {28, dyn.previousAcceleration, R},
               {FixedWorldBinding, b.worldSelection, R}});
    else
        b.Add("euler", "seed_avbd_model_displacement", blocks,
              {{3, dyn.smoothAcceleration, R},
               {4, dyn.velocities, R},
               {21, cfg.settings, R},
               {26, motion, W},
               {27, graph, R},
               {28, dyn.previousAcceleration, R},
               {FixedWorldBinding, b.worldSelection, R}});

    const auto indirect = [&](const char *module, const char *entry, uint32_t grid, std::initializer_list<Use> uses) {
        auto pass = b.Dispatch(module, entry, 1, uses);
        pass.indirectArguments =
            ComputeWorkRange{grids, uint64_t{grid} * sizeof(ModelWords), ComputeIndirectArguments::ByteSize};
        return pass;
    };
    const auto rows = [&](const char *entry, std::initializer_list<Use> bindings) {
        return indirect("contact_avbd_dual", entry, rowGrid, bindings);
    };
    b.dispatches.push_back(
        rows(stabilizePose ? "avbd_setup_stabilized_rows" : "avbd_setup_rows", {{0, cfg.settings, R},
                                                                                {1, accepted, R},
                                                                                {2, cfg.rowStore, R},
                                                                                {3, cfg.columnStore, R},
                                                                                {4, dyn.velocities, R},
                                                                                {5, stream.records, R},
                                                                                {6, states, W},
                                                                                {13, factors, R}}));
    auto history = PrepareAvbdHistory(b, model, cfg, dyn, accepted, stream.records, states, dyn.geometryFrames, motion,
                                      {grids, rowGrid * sizeof(ModelWords), ComputeIndirectArguments::ByteSize},
                                      substeps, stabilizePose);
    b.dispatches.push_back(indirect("contact_avbd_primal", "avbd_pack_dense_rows", rowGrid,
                                    {{0, cfg.settings, R},
                                     {1, cfg.rowStore, R},
                                     {2, cfg.columnStore, R},
                                     {12, accepted, R},
                                     {13, denseBlocks, W},
                                     {14, denseJacobians, W},
                                     {20, dualLeaders, W},
                                     {21, dualLeaderCounts, RW}}));
    auto finalizeLeaders =
        b.Dispatch("contact_avbd_primal", "avbd_finalize_dual_leaders", 1,
                   {{0, cfg.settings, R}, {21, dualLeaderCounts, R}, {22, dualLeaderGrid, W, true}}, true);
    finalizeLeaders.groupCountY = 1;
    b.dispatches.push_back(std::move(finalizeLeaders));
    std::vector<ComputeWorkDispatch> primalSweep, stabilizationSweep;
    const auto sweepSize = std::min(colors, blocks);
    if (b.worlds == 1)
        b.singleWorldAvbdColorSlots.reserve(sweepSize);
    primalSweep.reserve(sweepSize);
    if (stabilizePose)
        stabilizationSweep.reserve(sweepSize);
    // Each body can introduce at most one new color after all its higher-priority neighbors.
    // Up to twelve blocks therefore finish coloring within twelve rounds without overflow.
    for (uint32_t color = 0; color < sweepSize; ++color) {
        const bool overflow = color + 1 == colors;
        const auto uniform = b.BindAvbdColor(color, model.dimensions.layout[3]);
        if (b.worlds == 1)
            b.singleWorldAvbdColorSlots.push_back(uniform);
        const auto solveColor = [&](const char *entry, uint32_t rowState) {
            return indirect("contact_avbd_primal", entry, color,
                            {{0, cfg.settings, R},
                             {15, denseBlocks, R},
                             {16, denseJacobians, R},
                             {3, dyn.mass, R},
                             {4, motion, RW},
                             {5, rowState, R},
                             {6, graph, R},
                             {10, uniform, R},
                             {17, primalReject, RW}});
        };
        primalSweep.push_back(solveColor(overflow ? "avbd_primal_overflow_components" : "avbd_primal_color", states));
        if (stabilizePose)
            stabilizationSweep.push_back(
                solveColor(overflow ? "avbd_project_overflow_components" : "avbd_project_color", positionRows));
    }
    auto dualUpdate = b.Dispatch("contact_avbd_dual", "avbd_update_leader_dual", 1,
                                 {{0, cfg.settings, R},
                                  {2, cfg.rowStore, R},
                                  {6, states, RW},
                                  {9, motion, R},
                                  {19, denseBlocks, R},
                                  {20, denseJacobians, R},
                                  {21, dualLeaders, R},
                                  {22, dualLeaderCounts, R}});
    dualUpdate.indirectArguments = ComputeWorkRange{dualLeaderGrid, 0, ComputeIndirectArguments::ByteSize};
    for (uint32_t i = 1; i < InxPhyGpuContactSolver::IterationCount; ++i) {
        b.dispatches.insert(b.dispatches.end(), primalSweep.begin(), primalSweep.end());
        b.dispatches.push_back(dualUpdate);
    }
    static_assert(InxPhyGpuContactSolver::IterationCount > 0);
    b.dispatches.insert(b.dispatches.end(), std::make_move_iterator(primalSweep.begin()),
                        std::make_move_iterator(primalSweep.end()));
    b.dispatches.push_back(std::move(dualUpdate));

    b.Add("contact_avbd_primal", "avbd_save_velocity_motion", cfg.nv,
          {{0, cfg.settings, R},
           {4, motion, RW},
           {6, graph, R},
           {18, velMotion, W},
           {FixedWorldBinding, b.worldSelection, R}});
    if (stabilizePose) {
        b.dispatches.push_back(rows("avbd_stabilize_rows", {{0, cfg.settings, R},
                                                            {1, accepted, R},
                                                            {2, cfg.rowStore, R},
                                                            {6, states, R},
                                                            {19, denseBlocks, R},
                                                            {20, denseJacobians, R},
                                                            {23, velMotion, R},
                                                            {24, positionRows, W}}));
        b.dispatches.insert(b.dispatches.end(), std::make_move_iterator(stabilizationSweep.begin()),
                            std::make_move_iterator(stabilizationSweep.end()));
    }

    // A failed primal factorization may not publish reactions or replace accepted history.
    b.dispatches.push_back(b.Bind("contact_avbd_status", "avbd_check_step", 1, checkBindings));
    b.Add("contact_avbd_primal", "avbd_finalize_acceleration", cfg.nv,
          {{0, cfg.settings, R},
           {4, motion, RW},
           {7, dyn.velocities, R},
           {9, cfg.acceleration, W},
           {12, accepted, R},
           {19, velMotion, R},
           {FixedWorldBinding, b.worldSelection, R}});
    b.dispatches.push_back(rows("avbd_publish_reactions", {{0, cfg.settings, R},
                                                           {1, accepted, R},
                                                           {2, cfg.rowStore, R},
                                                           {3, cfg.columnStore, R},
                                                           {6, states, R},
                                                           {9, motion, R},
                                                           {10, cfg.constraintState, W},
                                                           {12, cfg.acceleration, R}}));
    ContactResponse response{cfg.acceleration,  cfg.status, cfg.contactTopology, NoModelIndex, {}, cfg.settings,
                             cfg.worldDefaults, {}};
    response.historyPublication = std::move(history);
    if (dyn.sceneMotion != NoModelIndex)
        response.solvedSceneDisplacement = motion;
    response.constraintSources.fill(NoModelIndex);
    const uint32_t sources[]{
        cfg.settings,        cfg.counters,   cfg.rowStore, cfg.columnStore,
        cfg.constraintState, stream.records, dyn.mass,     b.Shared("massAdjacency", model.massAdjacency)};
    std::copy(std::begin(sources), std::end(sources), response.constraintSources.begin());
    response.constraintRows = cfg.rows;
    response.constraintColumns = cfg.columns;
    response.rigidContactColumns = cfg.rigidContactColumns;
    response.contactWakeWork = cfg.contactWork;
    response.detectContacts = cfg.detectContacts;
    AppendContactReportCapture(b, model, stream, dyn, wake, contactReports, substeps, swept, cfg, response);
    return response;
}

} // namespace

ContactResponse AddContactResponse(StepBuilder &b, const InxPhyGpuModel &model, const ContactSlots &stream,
                                   InxPhyGpuCollisionCapacity capacity, const InxPhyGpuContactSolver &solver,
                                   float timestep, const ContactDynamics &dyn, uint32_t factors, uint32_t inverse,
                                   bool contactReports, uint32_t substeps, const rhi::DeviceLimits &deviceLimits,
                                   const SceneWakeWork &wake, uint32_t sceneJoints, uint32_t jointParameters,
                                   SweptContactReports swept, bool independentScene, bool hasArticulatedBodies)
{
    const bool independentBodies = independentScene && !hasArticulatedBodies && model.jointConstraints.empty();
    auto cfg = BuildConstraintSolverConfig(b, model, stream, capacity, solver, timestep, dyn, deviceLimits, wake,
                                           sceneJoints, swept, substeps, independentBodies);
    AppendContactRowBuilder(b, model, stream, dyn, wake, sceneJoints, cfg);
    AppendJointAndAxisLockRows(b, model, dyn, wake, sceneJoints, jointParameters, cfg);
    // Only independent scene free joints have six contiguous DOFs and 21 packed mass coefficients.
    if (!independentBodies)
        return AppendReducedAvbdSolver(b, model, stream, dyn, wake, cfg, factors, inverse, contactReports, substeps,
                                       swept);
    return AppendAvbdSolver(b, model, stream, dyn, wake, cfg, contactReports, factors, substeps, swept);
}

} // namespace infernux::physics::inxphygpu::detail
