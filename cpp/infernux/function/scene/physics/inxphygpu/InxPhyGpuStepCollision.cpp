// SPDX-FileCopyrightText: 2026 Infernux contributors
// SPDX-License-Identifier: Apache-2.0
//
// Broadphase sweep-and-prune, narrowphase collision dispatch assembly, and ray BVH stage builders.

#include "InxPhyGpuStepBuilder.h"

namespace infernux::physics::inxphygpu::detail
{

static uint32_t SweepEmitWorkers(uint32_t geometries, uint32_t capacity)
{
    if (geometries <= InxPhyGpuSweepTileWidth)
        return geometries;
    // Even a single surviving pair can follow a dense projected window. Bound
    // the serial scan per lane, independently of the output buffer capacity.
    constexpr uint64_t pairsPerLane = 8192;
    const uint64_t maxPairs = uint64_t{geometries} * (geometries - 1) / 2;
    const auto lanes = std::max<uint64_t>(geometries, (maxPairs + pairsPerLane - 1) / pairsPerLane);
    if (maxPairs > UINT32_MAX) {
        // The wide prefix kernel divides by a power of two. Stay within the
        // portable X dispatch limit of 65535 groups of 64 lanes.
        uint32_t workers = InxPhyGpuSweepTileWidth;
        while (workers < lanes && workers < (1u << 21))
            workers *= 2;
        return workers;
    }
    return static_cast<uint32_t>(std::max(lanes, std::min<uint64_t>({capacity, uint64_t{geometries} * 8, 65536})));
}

GeometrySlots BindGeometry(StepBuilder &b, const InxPhyGpuModel &model, const InxPhyGpuCollisionModel &collision,
                           bool rays)
{
    const auto count = model.dimensions.layout[0];
    return {b.Shared("geometries", model.geometries), b.Shared("localBounds", collision.bounds),
            count != 0 ? b.Slot(16 * uint64_t{count} * b.worlds) : b.Seed("geometryFrames", 16, nullptr),
            b.Shared("collisionShapes", collision.shapes),
            rays || collision.HasConvexData() ? b.BindConvexModel(collision) : NoModelIndex};
}

void AddSweepCandidates(StepBuilder &b, uint32_t ng, uint32_t dimensions, uint32_t bodyPose,
                        const GeometrySlots &geometry, const CandidateSlots &output, uint32_t jointState,
                        uint32_t meshMotion)
{
    constexpr uint32_t sweepTile = InxPhyGpuSweepTileWidth;
    const auto candidates = [&](std::string_view entry, std::string_view trackedEntry, uint32_t jobs,
                                std::initializer_list<Use> uses, bool readsMeshMotion = false) {
        if (jobs == 0)
            return;
        std::vector<Use> bindings(uses);
        if (jointState != NoModelIndex)
            bindings.push_back({16, jointState, R});
        if (readsMeshMotion)
            bindings.push_back({17, meshMotion, R});
        b.dispatches.push_back(
            b.BindAdmitted("broadphase", jointState == NoModelIndex ? entry : trackedEntry, jobs, bindings));
    };
    if (b.worlds > 1)
        b.ClearOnInitialize("sweepFrames", geometry.frames);
    if (ng <= sweepTile) {
        // Project and test the small domain in one workgroup per admitted World.
        const bool predict = meshMotion != NoModelIndex;
        candidates(predict ? "collide_candidate_tile_with_mesh_motion" : "collide_candidate_tile",
                   predict ? "collide_candidate_tile_with_mesh_motion_and_joint_state"
                           : "collide_candidate_tile_with_joint_state",
                   ng,
                   {{0, dimensions, R},
                    {1, output.settings, R},
                    {2, geometry.bounds, R},
                    {3, geometry.frames, W, true},
                    {9, output.rules, R},
                    {10, output.counts, W, true},
                    {11, output.pairs, W},
                    {14, geometry.geometries, R},
                    {15, bodyPose, R}},
                   predict);
        return;
    }
    const auto geometryWords = uint64_t{ng} * b.worlds;
    const auto scratch = [&](std::string name, uint64_t words) {
        return b.worlds > 1 ? b.Zero(std::move(name), words) : b.Slot(words);
    };
    const auto projected = scratch("sweepBounds", 28 * geometryWords);
    const uint32_t sorts[] = {scratch("sweepSort", 2 * geometryWords), scratch("sweepMerge", 2 * geometryWords)};
    const auto tiles = (ng - 1) / sweepTile + 1;
    const auto tileWords = uint64_t{tiles} * b.worlds;
    const auto ranges = scratch("sweepRanges", geometryWords);
    const bool perGeometry = uint64_t{ng} * (ng - 1u) / 2u > UINT32_MAX;
    const auto totals = scratch("sweepTileTotals", tileWords);
    const auto sweep = [&](std::string_view entry, uint32_t jobs, std::initializer_list<Use> uses) {
        b.AddAdmitted("broadphase", entry, jobs, uses);
    };
    std::vector<Use> projection{{0, dimensions, R},      {2, geometry.bounds, R}, {3, geometry.frames, W, true},
                                {4, projected, W, true}, {6, sorts[0], W, true},  {14, geometry.geometries, R},
                                {15, bodyPose, R}};
    const bool predict = meshMotion != NoModelIndex;
    if (predict)
        projection.push_back({17, meshMotion, R});
    b.dispatches.push_back(b.BindAdmitted(
        "broadphase", predict ? "sap_project_tiles_with_mesh_motion" : "sap_project_tiles", ng, projection));
    std::vector<uint32_t> strides;
    uint32_t currentSort = 0;
    if (ng > sweepTile) {
        constexpr uint32_t mergeBlockElements = 1024;
        constexpr uint32_t mergeBlockThreads = 256;
        const uint32_t blockGroups = (ng - 1) / mergeBlockElements + 1;
        sweep("sap_merge_blocks_1024", blockGroups * mergeBlockThreads,
              {{0, dimensions, R}, {5, sorts[currentSort], R}, {6, sorts[1 - currentSort], W, true}});
        currentSort = 1 - currentSort;
        if (perGeometry || tiles > 4 * sweepTile) {
            for (uint64_t width = sweepTile; width < mergeBlockElements && width < ng; width *= 2) {
                const auto stride = static_cast<uint32_t>(width);
                const ModelWords values{stride, stride / sweepTile, 0, 0};
                strides.push_back(b.Seed("sweepStride" + std::to_string(stride), 4, &values));
            }
        }
        for (uint64_t width = mergeBlockElements; width < ng; width *= 2) {
            const auto stride = static_cast<uint32_t>(width);
            const ModelWords values{stride, stride / sweepTile, 0, 0};
            const auto settings = b.Seed("sweepStride" + std::to_string(stride), 4, &values);
            strides.push_back(settings);
            sweep("sap_merge", ng,
                  {{0, dimensions, R},
                   {1, settings, R},
                   {5, sorts[currentSort], R},
                   {6, sorts[1 - currentSort], W, true}});
            currentSort = 1 - currentSort;
        }
    }
    sweep("sap_find_ranges", ng,
          {{0, dimensions, R},
           {4, projected, R},
           {5, sorts[currentSort], R},
           {8, ranges, W, true},
           {10, output.counts, W, true},
           {13, totals, W, true}});
    // Above the uint32 pair-count boundary, scan 64-bit tile prefixes so large
    // support windows (such as a static ground plane) still distribute evenly
    // across all emit workers without uint32 wraparound.
    if (perGeometry) {
        const uint32_t prefixes64[] = {scratch("sweepTilePrefix64A", 2 * tileWords),
                                       scratch("sweepTilePrefix64B", 2 * tileWords)};
        sweep("sap_widen_tiles_64", tiles, {{0, dimensions, R}, {7, totals, R}, {19, prefixes64[0], W, true}});
        uint32_t currentScan64 = 0;
        for (const auto settings : strides) {
            sweep("sap_scan_tiles_64", tiles,
                  {{0, dimensions, R},
                   {1, settings, R},
                   {18, prefixes64[currentScan64], R},
                   {19, prefixes64[1 - currentScan64], W, true}});
            currentScan64 = 1 - currentScan64;
        }
        candidates("sap_emit_pairs_64", "sap_emit_pairs_64_with_joint_state",
                   output.emitWorkers ? output.emitWorkers : ng,
                   {{0, dimensions, R},
                    {1, output.settings, R},
                    {4, projected, R},
                    {5, sorts[currentSort], R},
                    {7, ranges, R},
                    {9, output.rules, R},
                    {10, output.counts, RW},
                    {11, output.pairs, W},
                    {20, prefixes64[currentScan64], R}});
        return;
    }
    const uint32_t prefixes[] = {totals, scratch("sweepTilePrefix", tileWords)};
    uint32_t currentScan = 0;
    if (tiles <= 4 * sweepTile) {
        // Each lane scans a short, contiguous run of tile totals.
        sweep("sap_scan_world_tiles", 1, {{0, dimensions, R}, {7, prefixes[0], R}, {8, prefixes[1], W, true}});
        currentScan = 1;
    } else {
        for (const auto settings : strides) {
            sweep("sap_scan_tiles", tiles,
                  {{0, dimensions, R},
                   {1, settings, R},
                   {7, prefixes[currentScan], R},
                   {8, prefixes[1 - currentScan], W, true}});
            currentScan = 1 - currentScan;
        }
    }
    candidates("sap_emit_pairs", "sap_emit_pairs_with_joint_state", output.emitWorkers ? output.emitWorkers : ng,
               {{0, dimensions, R},
                {1, output.settings, R},
                {4, projected, R},
                {5, sorts[currentSort], R},
                {7, ranges, R},
                {9, output.rules, R},
                {10, output.counts, RW},
                {11, output.pairs, W},
                {12, prefixes[currentScan], R}});
}

ContactSlots AddCollision(StepBuilder &b, const InxPhyGpuModel &model, const InxPhyGpuCollisionModel &collision,
                          uint32_t dimensions, uint32_t bodyPose, const GeometrySlots &geometry,
                          InxPhyGpuCollisionCapacity capacity, float minimumRestitutionSpeed,
                          CollisionPredictionInputs prediction)
{
    const auto ng = model.dimensions.layout[0];
    const auto frames = geometry.frames, shapes = geometry.shapes, data = geometry.data;
    const auto batchCapacity = uint64_t{capacity.candidatesPerWorld} * b.worlds;
    if (batchCapacity > UINT32_MAX)
        throw std::length_error("inxphygpu scene batch exceeds the candidate index range");
    const auto pairCounts = b.Slot(b.worlds, BufferUsageFlags::TransferSource);
    const auto pairs = b.TransientScratch("collisionCandidates", 4 * batchCapacity);
    const auto rules = b.Shared("collisionPairRules", collision.pairRules);
    constexpr uint32_t boundsFilters = 15;
    constexpr uint32_t parentFilter = 16;
    const auto filters = boundsFilters | (collision.filterConnectedBodies ? parentFilter : 0);
    const auto emitWorkers = SweepEmitWorkers(ng, capacity.candidatesPerWorld);
    const ModelWords options{0, capacity.candidatesPerWorld, filters, emitWorkers};
    const auto emitSettings = b.Seed("sweepEmission", 4, &options);
    if (collision.hasJointSuppression &&
        (b.sceneJointState == NoModelIndex || b.sceneJointCount != collision.pairRules[ng][1]))
        throw std::logic_error("inxphygpu collision suppression requires its matching per-world joint state");
    uint32_t meshMotion = NoModelIndex;
    constexpr uint32_t meshMotionWords = 12;
    if (prediction.bodies != NoModelIndex) {
        meshMotion = b.Slot(meshMotionWords * uint64_t{ng} * b.worlds);
        if (b.worlds > 1)
            b.ClearOnInitialize("meshSpeculativeMotion", meshMotion);
        const auto ccdModes = model.sceneContinuousCollision.empty()
                                  ? b.Zero("discreteMeshMotionModes", 4)
                                  : b.Shared("meshSpeculativeModes", model.sceneContinuousCollision);
        b.AddAdmitted("mesh_speculative_motion", "prepare_mesh_speculative_motion", ng,
                      {{0, dimensions, R},
                       {1, geometry.geometries, R},
                       {2, geometry.bounds, R},
                       {3, prediction.bodies, R},
                       {4, bodyPose, R},
                       {5, prediction.velocities, R},
                       {6, prediction.timesteps, R},
                       {7, ccdModes, R},
                       {8, meshMotion, W, true},
                       {9, prediction.prescribed, R},
                       {10, prediction.fixedSteps, R}});
    }
    AddSweepCandidates(b, ng, dimensions, bodyPose, geometry, {pairCounts, pairs, rules, emitSettings, emitWorkers},
                       collision.hasJointSuppression ? b.sceneJointState : NoModelIndex, meshMotion);

    constexpr uint64_t workerLimit = 8192;
    const auto pairUpperBound = std::min(workerLimit, uint64_t{ng} * (ng - 1) / 2) * b.worlds;
    const bool advanced = collision.convexPairs || collision.heightfields || collision.triangleMeshes;
    const auto convexWorkers =
        advanced ? static_cast<uint32_t>(std::min({batchCapacity, workerLimit, pairUpperBound})) : 0u;
    // Box pairs use the dedicated SAT manifold in the primitive pass.
    constexpr uint32_t convexManifolds = 2;
    const auto materials = b.BindCollisionMaterials(collision);
    const std::array<ModelWords, 2> narrowOptions{
        {{ng, capacity.candidatesPerWorld, capacity.contactsPerWorld, convexWorkers},
         {collision.convexPairs ? convexManifolds : 0u, FloatWord(minimumRestitutionSpeed), b.worlds,
          b.sceneMaterialStride}}};
    const auto settings = b.Seed("contactSettings", 8, &narrowOptions);
    const auto counts = b.Slot(b.worlds, BufferUsageFlags::TransferSource);
    const auto contacts = b.TransientScratch("contactRecords", 40 * uint64_t{b.worlds} * capacity.contactsPerWorld,
                                             BufferUsageFlags::TransferSource);
    const auto arguments = b.OverwrittenScratch("narrowArgs", 12, BufferUsageFlags::Indirect);
    const auto spans = b.OverwrittenScratch("pairSpans", uint64_t{b.worlds} + 1);
    const auto status = b.Slot(b.worlds);
    const auto advancedPairCount = b.OverwrittenScratch("advancedCount", 1);
    const auto advancedPairs = convexWorkers != 0 ? b.TransientScratch("advancedPairs", batchCapacity) : NoModelIndex;
    const auto meshFallbackWork =
        convexWorkers != 0 ? b.OverwrittenScratch("meshFallback", 4, BufferUsageFlags::Indirect) : NoModelIndex;
    const auto rowGrid = b.OverwrittenScratch("contactRowGrid", 4, BufferUsageFlags::Indirect);
    const auto rowTileCount = b.OverwrittenScratch("contactTileCount", 1);
    b.Add("primitive_contacts", b.worlds == 1 ? "prepare_single_world_narrowphase" : "prepare_narrowphase", 1,
          {{0, settings, R},
           {4, spans, W, true},
           {7, counts, W, true},
           {8, arguments, W, true},
           {9, pairCounts, R},
           {10, status, W, true},
           {12, advancedPairCount, W, true},
           {26, rowGrid, W, true},
           {27, rowTileCount, W, true}});
    b.dispatches.back().groupCountY = 1;
    auto narrow =
        convexWorkers != 0
            ? b.Dispatch("primitive_contacts", "collide_primitives_with_advanced", static_cast<uint32_t>(batchCapacity),
                         {{0, settings, R},
                          {1, frames, R},
                          {2, shapes, R},
                          {3, pairs, R},
                          {4, spans, R},
                          {5, materials, R},
                          {6, contacts, W},
                          {7, counts, RW},
                          {12, advancedPairCount, RW},
                          {13, advancedPairs, W}})
            : b.Dispatch("primitive_contacts", "collide_primitives", static_cast<uint32_t>(batchCapacity),
                         {{0, settings, R},
                          {1, frames, R},
                          {2, shapes, R},
                          {3, pairs, R},
                          {4, spans, R},
                          {5, materials, R},
                          {6, contacts, W},
                          {7, counts, RW}});
    LinearGrid(narrow);
    narrow.indirectArguments = ComputeWorkRange{arguments, 0, ComputeIndirectArguments::ByteSize};
    b.dispatches.push_back(std::move(narrow));

    if (convexWorkers != 0) {
        b.Add("primitive_contacts", "prepare_advanced_narrowphase", 1,
              {{0, settings, R}, {8, arguments, RW}, {12, advancedPairCount, R}, {14, meshFallbackWork, W, true}});
        b.dispatches.back().groupCountY = 1;
        const auto &convexWords = collision.ConvexWords();
        const auto &layout = convexWords[0];
        const auto polygonRecords = 5 * uint64_t{convexWords[1][3]};
        const auto candidateRecords = 2 * uint64_t{convexWords[3][2]};
        const auto workerRecords = 2 * uint64_t{layout[1]} + layout[2] + std::max(polygonRecords, candidateRecords);
        // Narrowphase workers own their temporary polytope and horizon. No
        // contact history or published output refers to these allocations.
        const auto scratch = b.TransientScratch("narrowphasePolytope", 4 * convexWorkers * workerRecords);
        const auto horizon = b.TransientScratch("narrowphaseHorizon", uint64_t{convexWorkers} * layout[3]);
        const auto narrowphase = [&](std::string_view module, std::string_view name) {
            auto dispatch = b.Dispatch(module, name, convexWorkers,
                                       {{0, settings, R},
                                        {1, frames, R},
                                        {2, shapes, R},
                                        {3, pairs, R},
                                        {4, spans, R},
                                        {5, materials, R},
                                        {6, contacts, W},
                                        {7, counts, RW},
                                        {8, data, R},
                                        {9, scratch, W},
                                        {10, horizon, W},
                                        {11, status, RW},
                                        {12, advancedPairCount, R},
                                        {13, advancedPairs, R}});
            LinearGrid(dispatch);
            dispatch.indirectArguments =
                ComputeWorkRange{arguments, sizeof(ModelWords), ComputeIndirectArguments::ByteSize};
            b.dispatches.push_back(std::move(dispatch));
        };
        if (collision.convexPairs)
            narrowphase("convex_contacts", "collide_convex");
        if (collision.heightfields)
            narrowphase("heightfield_contacts", "collide_heightfield");
        if (collision.triangleMeshes) {
            const auto sweepMotion =
                meshMotion == NoModelIndex ? b.Zero("unusedMeshSpeculativeMotion", meshMotionWords) : meshMotion;
            const auto meshFallbackPairs = b.TransientScratch("meshFallbackPairs", batchCapacity);
            auto fastDispatch =
                b.Dispatch("triangle_mesh_contacts", "collide_triangle_mesh_fast", static_cast<uint32_t>(batchCapacity),
                           {{0, settings, R},
                            {1, frames, R},
                            {2, shapes, R},
                            {3, pairs, R},
                            {4, spans, R},
                            {5, materials, R},
                            {6, contacts, W},
                            {7, counts, RW},
                            {8, data, R},
                            {12, advancedPairCount, R},
                            {13, advancedPairs, R},
                            {14, meshFallbackWork, RW},
                            {15, meshFallbackPairs, W},
                            {19, sweepMotion, R}});
            LinearGrid(fastDispatch);
            fastDispatch.indirectArguments =
                ComputeWorkRange{arguments, 2 * sizeof(ModelWords), ComputeIndirectArguments::ByteSize};
            b.dispatches.push_back(std::move(fastDispatch));

            auto fbDispatch = b.Dispatch("triangle_mesh_contacts", "collide_triangle_mesh", convexWorkers,
                                         {{0, settings, R},
                                          {1, frames, R},
                                          {2, shapes, R},
                                          {3, pairs, R},
                                          {4, spans, R},
                                          {5, materials, R},
                                          {6, contacts, W},
                                          {7, counts, RW},
                                          {8, data, R},
                                          {9, scratch, W},
                                          {10, horizon, W},
                                          {11, status, RW},
                                          {17, meshFallbackWork, R},
                                          {18, meshFallbackPairs, R},
                                          {19, sweepMotion, R}});
            LinearGrid(fbDispatch);
            fbDispatch.indirectArguments =
                ComputeWorkRange{meshFallbackWork, sizeof(uint32_t), ComputeIndirectArguments::ByteSize};
            b.dispatches.push_back(std::move(fbDispatch));
        }
    }
    return {pairCounts, counts, contacts, status, rules, materials, rowGrid, rowTileCount};
}

ContactSlots BindEmptyContactStream(StepBuilder &b)
{
    const auto counts = b.Zero("emptyContactCounts", b.worlds, BufferUsageFlags::TransferSource);
    const auto records = b.Zero("emptyContactRecords", 40, BufferUsageFlags::TransferSource);
    return {counts, counts, records, counts, NoModelIndex, NoModelIndex, NoModelIndex, NoModelIndex};
}

RaySlots AddRayWork(StepBuilder &b, const InxPhyGpuModel &model, const InxPhyGpuCollisionModel &collision,
                    const GeometrySlots &geometry, InxPhyGpuRayBatchLayout layout,
                    std::vector<ComputeWorkDispatch> &work, bool published)
{
    const auto worlds = published ? 1u : b.worlds;
    const auto inputRows = layout.sharedRays ? 1u : worlds;
    const auto rayTotal = uint64_t{layout.raysPerWorld} * worlds;
    if (rayTotal > UINT32_MAX)
        throw std::length_error("inxphygpu ray batch exceeds the shader address space");
    const auto inputs = b.Seed("rays", 12 * uint64_t{layout.raysPerWorld} * inputRows, nullptr);
    // Scene queries attach the actual result allocation when they are prepared.
    const auto hits = b.Slot(8 * (published ? 1u : rayTotal), BufferUsageFlags::TransferSource);
    const auto geometryCount = model.dimensions.layout[0];
    const ModelWords settings{geometryCount, layout.raysPerWorld, inputRows, 0};
    const auto query = b.Seed("raySettings", 4, &settings);
    const auto &index = b.EnsureRayIndex(model, collision);
    const auto nodes = b.Shared("rayIndex", index.records);
    const auto bounds = b.Zero("rayBounds", 8 * uint64_t{std::max(1u, index.nodeCount)} * worlds);
    const auto metadata = b.Shared("rayGeometry", collision.rayGeometry);
    const auto describeFrames = [&](ComputeWorkDispatch &dispatch) {
        if (!published || geometryCount == 0)
            return;
        // Frozen queries project and refit just one selected world into the prefix.
        // The rest of the numerical scratch may be uninitialized before its first step.
        for (auto &binding : dispatch.bindings)
            if (binding.range.slot == geometry.frames)
                binding.range.byteSize = uint64_t{geometryCount} * 4 * sizeof(ModelVector);
    };
    const auto refit = [&](uint32_t first, uint32_t count, bool complete) {
        const ModelWords options{geometryCount, first, 0, 0};
        const auto slot = b.Seed(first == 0 ? "rayRefitSubtrees" : "rayRefitRoot", 4, &options);
        work.push_back(b.Dispatch(
            "ray_bvh_refit", "refit_ray_bvh", count,
            {{0, slot, R}, {1, geometry.bounds, R}, {2, nodes, R}, {3, bounds, RW, complete}, {4, geometry.frames, R}},
            true));
        describeFrames(work.back());
    };
    if (index.refitSubtrees != 0) {
        refit(0, index.refitSubtrees, !index.refitRoot);
        if (index.refitRoot)
            refit(index.refitSubtrees, 1, true);
    }
    const auto trace = [&](const char *entry, uint32_t count) {
        auto dispatch = b.Dispatch("ray_queries", entry, count,
                                   {{0, query, R},
                                    {1, inputs, R},
                                    {2, geometry.frames, R},
                                    {3, geometry.shapes, R},
                                    {4, metadata, R},
                                    {5, geometry.data, R},
                                    {7, hits, W, true},
                                    {8, nodes, R},
                                    {9, bounds, R}});
        describeFrames(dispatch);
        return dispatch;
    };
    work.push_back(trace("raycast_worlds", layout.raysPerWorld));
    RaySlots result{};
    result.particlePoses = geometry.geometries;
    result.particleShapes = geometry.shapes;
    result.particleCold = geometry.data;
    result.inputs = inputs;
    result.hits = hits;
    result.settings = query;
    result.metadata = metadata;
    if (published) {
        result.traceAll = trace("raycast_world_all", 1);
        result.inputSettings = b.Seed("packedSceneRaySettings", 8, nullptr);
        // Only the selected external views are bound in the prepared packet.
        result.pack =
            b.Dispatch("ray_queries", "pack_scene_rays", layout.raysPerWorld,
                       {{10, result.inputSettings, R}, {11, inputs, R}, {12, inputs, R}, {13, inputs, W, true}});
        result.outputSettings = b.Seed("projectedSceneRaySettings", 8, nullptr);
        result.project = b.Dispatch("ray_queries", "project_scene_hits", layout.raysPerWorld,
                                    {{14, result.outputSettings, R},
                                     {1, inputs, R},
                                     {15, hits, R},
                                     {16, hits, W, true},
                                     {17, hits, W, true},
                                     {18, hits, W, true},
                                     {19, hits, W, true}});
        if (geometryCount != 0) {
            result.closestSettings = b.Slot(8, BufferUsageFlags::TransferDestination);
            result.closestResult = b.Slot(4, BufferUsageFlags::TransferSource);
            result.closest = b.Dispatch("ray_queries", "closest_collider_point", 1,
                                        {{2, geometry.frames, R},
                                         {3, geometry.shapes, R},
                                         {5, geometry.data, R},
                                         {24, result.closestSettings, R},
                                         {25, result.closestResult, W, true}});
            describeFrames(result.closest);
            result.closest.groupCountY = 1;
            result.overlapRequest = b.Slot(16, BufferUsageFlags::TransferDestination);
            result.overlapMask = b.Slot((uint64_t{geometryCount} + 31) / 32, BufferUsageFlags::TransferSource);
            result.overlap = b.Dispatch("ray_queries", "overlap_scene_shapes", geometryCount,
                                        {{2, geometry.frames, R},
                                         {3, geometry.shapes, R},
                                         {4, metadata, R},
                                         {5, geometry.data, R},
                                         {20, geometry.bounds, R},
                                         {26, result.overlapRequest, R},
                                         {27, result.overlapMask, W, true}});
            describeFrames(result.overlap);
            result.overlap.groupCountY = 1;
        }
    }
    return result;
}

RaySlots AddPublishedQuerySlots(StepBuilder &b, const InxPhyGpuModel &model, const InxPhyGpuCollisionModel &collision,
                                const GeometrySlots &geometry, InxPhyGpuRayBatchLayout layout)
{
    if (layout.raysPerWorld > UINT32_MAX)
        throw std::length_error("inxphygpu ray batch exceeds the shader address space");
    const auto geometryCount = model.dimensions.layout[0];
    const ModelWords settings{geometryCount, layout.raysPerWorld, 1u, 0};
    const auto query = b.Seed("raySettings", 4, &settings);
    const auto metadata = b.Shared("rayGeometry", collision.rayGeometry);
    const auto describeFrames = [&](ComputeWorkDispatch &dispatch) {
        if (geometryCount == 0)
            return;
        for (auto &binding : dispatch.bindings)
            if (binding.range.slot == geometry.frames)
                binding.range.byteSize = uint64_t{geometryCount} * 4 * sizeof(ModelVector);
    };
    RaySlots result{};
    result.particlePoses = geometry.geometries;
    result.particleShapes = geometry.shapes;
    result.particleCold = geometry.data;
    result.settings = query;
    result.metadata = metadata;
    result.lazyRayBvh = true;
    if (geometryCount != 0) {
        result.closestSettings = b.Slot(8, BufferUsageFlags::TransferDestination);
        result.closestResult = b.Slot(4, BufferUsageFlags::TransferSource);
        result.closest = b.Dispatch("ray_queries", "closest_collider_point", 1,
                                    {{2, geometry.frames, R},
                                     {3, geometry.shapes, R},
                                     {5, geometry.data, R},
                                     {24, result.closestSettings, R},
                                     {25, result.closestResult, W, true}});
        describeFrames(result.closest);
        result.closest.groupCountY = 1;
        result.overlapRequest = b.Slot(16, BufferUsageFlags::TransferDestination);
        result.overlapMask = b.Slot((uint64_t{geometryCount} + 31) / 32, BufferUsageFlags::TransferSource);
        result.overlap = b.Dispatch("ray_queries", "overlap_scene_shapes", geometryCount,
                                    {{2, geometry.frames, R},
                                     {3, geometry.shapes, R},
                                     {4, metadata, R},
                                     {5, geometry.data, R},
                                     {20, geometry.bounds, R},
                                     {26, result.overlapRequest, R},
                                     {27, result.overlapMask, W, true}});
        describeFrames(result.overlap);
        result.overlap.groupCountY = 1;
    }
    return result;
}

BodyBoundsSlots AddPublishedBodyBounds(StepBuilder &b, const GeometrySlots &geometry, uint32_t metadata,
                                       uint32_t bodyCount, const std::vector<ModelGeometry> &geometries,
                                       std::vector<uint32_t> bodyRows)
{
    const auto count = static_cast<uint32_t>(bodyRows.size());
    if (count == 0)
        return {};
    std::vector<uint32_t> indices(bodyCount, NoModelIndex);
    for (uint32_t index = 0; index < count; ++index)
        indices[bodyRows[index]] = index;
    std::vector<std::array<uint32_t, 2>> ranges(count, {NoModelIndex, 0});
    // The scene cooker emits every body's leaves contiguously in author order.
    for (uint32_t row = 0; row < geometries.size(); ++row) {
        const auto index = indices[geometries[row].indices[0]];
        if (index != NoModelIndex) {
            auto &range = ranges[index];
            range[0] = std::min(range[0], row);
            range[1] = row + 1;
        }
    }
    const auto rangeStorage = b.Shared("queryBodyGeometryRanges", ranges);
    const auto request = b.Slot(12, BufferUsageFlags::TransferDestination);
    const auto mask = b.Slot((uint64_t{count} + 31) / 32, BufferUsageFlags::TransferSource);
    auto select = b.Dispatch("ray_queries", "select_body_bounds", count,
                             {{2, geometry.frames, R},
                              {3, geometry.shapes, R},
                              {4, metadata, R},
                              {20, geometry.bounds, R},
                              {21, rangeStorage, R},
                              {22, request, R},
                              {23, mask, W, true}});
    select.bindings.front().range.byteSize = geometries.size() * 4 * sizeof(ModelVector);
    return {request, mask, std::move(bodyRows), std::move(select)};
}

} // namespace infernux::physics::inxphygpu::detail
