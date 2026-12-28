// SPDX-FileCopyrightText: 2026 Infernux contributors
// SPDX-License-Identifier: Apache-2.0
//
// Top-level GPU physics step compilation: kinematics, fused rigid-body dynamics, solver integration, and substeps.

#include "InxPhyGpuStepBuilder.h"

namespace infernux::physics::inxphygpu
{
using namespace detail;

uint32_t InxPhyGpuCollisionCapacity::SceneImpactCapacity(const InxPhyGpuModel &model, uint32_t scale)
{
    // Each struck body can itself sweep during the rest of the step. The
    // dispatch schedule and the device-side report budget must grow together.
    uint32_t sources = 0;
    for (const auto &row : model.sceneContinuousCollision) {
        if (row[2] != 0 && ++sources == 8u)
            break;
    }
    // Bound the unrolled schedule by actual rounds, including when a
    // larger scale survives a change in the number of continuous bodies.
    constexpr uint32_t maxRounds = INX_CCD_MAX_ROUNDS;
    return sources ? std::min(maxRounds, std::max(6u, 4u * sources) * scale) : 0u;
}

namespace
{
const char *IndependentDynamicsEntry(bool fuseKinematics, bool sceneDynamics)
{
    return fuseKinematics
               ? (sceneDynamics ? "prepare_fused_kinematics_damped_independent_dynamics"
                                : "prepare_fused_kinematics_independent_dynamics")
               : (sceneDynamics ? "prepare_fused_damped_independent_dynamics" : "prepare_fused_independent_dynamics");
}
} // namespace

std::shared_ptr<rhi::PreparedComputeBatch>
InxPhyGpuStep::PreparePrograms(rhi::ComputeHost &host, ShaderCodeTarget target, const InxPhyGpuModel &model,
                               const InxPhyGpuWorldInitialState &initial, PhysicsFixedInputs input,
                               const InxPhyGpuCollisionModel &collision, InxPhyGpuCollisionCapacity capacity,
                               const InxPhyGpuContactSolver &solver, uint32_t substeps)
{
    std::vector<std::shared_ptr<rhi::ComputeKernel>> programs;
    (void)Build(host, target, model, 1, input.duration, ModelVector{input.gravity.x, input.gravity.y, input.gravity.z},
                &collision, capacity, &solver, {1, true}, 16, true, substeps, {}, {}, {{&initial, &model}}, &programs);
    auto result = rhi::PreparedComputeBatch::CreatePipelinePreparation(host, programs);
    (void)result->PreparePipelines();
    return result;
}

std::pair<uint32_t, std::shared_ptr<rhi::PreparedComputeBatch>>
InxPhyGpuStep::PrepareCoreScenePrograms(rhi::ComputeHost &host, ShaderCodeTarget target, uint32_t substeps,
                                        bool independentRigidDynamics, bool sceneDynamics, bool triangleMeshes)
{
    if (substeps == 0)
        throw std::invalid_argument("inxphygpu fixed substeps must be positive");
    StepBuilder b(host, target, 1, nullptr, true);
    if (triangleMeshes) {
        // Both entries bind resources in ascending slot order and are reused across scene layouts.
        b.PrepareKernelInBindingOrder("triangle_mesh_contacts", "collide_triangle_mesh");
        b.PrepareKernelInBindingOrder("triangle_mesh_contacts", "collide_triangle_mesh_fast");
    }
    // Keep the dispatch binding order: shared kernels also own the positional
    // buffer contract consumed by the normal Build below.
    b.Kernel("body_controls", "apply_device_body_impulses", {0, 1, 2, 5, 6, 23, 29, 30});
    b.Kernel("body_controls", "gather_device_body_motion", {0, 1, 2, 5, 6, 23, 29, 31});
    b.Kernel("body_controls", "publish_body_states", {0, 1, 2, 5, 6, 7, 9, 12, 13, 14, 15, 16, 23});
    // A collider-backed scene cannot fuse kinematics into its mass preparation.
    // These are the same single-world initialization kernels selected in Build;
    // they require no shape cooking, mass values, or second runtime World.
    b.Kernel("position", "kinematics_branch", {0, 1, 2, 3, 4, 5, 6, 7, 13});
    if (independentRigidDynamics && host.device.GetCapabilities().limits.maxStorageBuffersPerStage >= 20) {
        if (sceneDynamics)
            b.Kernel("mass_solve", IndependentDynamicsEntry(false, true),
                     {0, 1, 9, 11, 14, 23, 25, 28, 30, 34, 35, 36, 37, 38, 39, 40, 41, 24, 26, 27});
        else
            b.Kernel("mass_solve", IndependentDynamicsEntry(false, false),
                     {0, 1, 9, 11, 14, 23, 25, 28, 30, 34, 35, 36, 37, 38, 39, 40, 41, 24});
    }
    if (substeps > 1) {
        b.Kernel("fixed_substeps", "begin_substeps", {5});
        b.Kernel("fixed_substeps", "advance_substep", {5});
        b.Kernel("body_controls", "advance_commanded_substep", {0, 1, 2, 3, 5, 7, 8, 11, 12, 15, 16, 22});
    }
    const auto programs = b.Programs();
    auto result = rhi::PreparedComputeBatch::CreatePipelinePreparation(host, programs);
    return {static_cast<uint32_t>(programs.size()), std::move(result)};
}

std::shared_ptr<rhi::PreparedComputeBatch> InxPhyGpuStep::PrepareStartupPrograms(rhi::ComputeHost &host,
                                                                                 ShaderCodeTarget target)
{
    const auto &limits = host.device.GetCapabilities().limits;
    std::vector<std::shared_ptr<rhi::ComputeKernel>> kernels;
    for (const auto &source : InxPhyGpuProgramSources) {
        const auto &program = LoadInxPhyGpuProgram(source.module, target, source.packedWorlds);
        for (const auto &entry : program.entries) {
            const auto [x, y, z] = entry.workgroupSize;
            if ((limits.maxComputeWorkgroupSize[0] && x > limits.maxComputeWorkgroupSize[0]) ||
                (limits.maxComputeWorkgroupSize[1] && y > limits.maxComputeWorkgroupSize[1]) ||
                (limits.maxComputeWorkgroupSize[2] && z > limits.maxComputeWorkgroupSize[2]) ||
                (limits.maxComputeWorkgroupInvocations && x * y * z > limits.maxComputeWorkgroupInvocations))
                continue;
            std::vector<rhi::ComputeBufferBinding> bindings;
            bindings.reserve(entry.bindings.size());
            for (const auto &resource : program.resources) {
                const std::array<uint32_t, 2> address{resource.set, resource.binding.binding};
                if (std::find(entry.bindings.begin(), entry.bindings.end(), address) != entry.bindings.end())
                    bindings.push_back({address[1], resource.binding.type, resource.binding.readOnlyStorage});
            }
            const auto storageCount = std::count_if(bindings.begin(), bindings.end(), [](const auto &binding) {
                return binding.type == rhi::BindingType::StorageBuffer;
            });
            if (limits.maxStorageBuffersPerStage == 0 || storageCount <= limits.maxStorageBuffersPerStage)
                kernels.push_back(InxPhyGpuKernelCache::Acquire(host, target, entry, std::move(bindings)));
        }
    }
    return rhi::PreparedComputeBatch::CreatePipelinePreparation(host, kernels);
}

PreparedInxPhyGpuStep InxPhyGpuStep::Build(rhi::ComputeHost &host, ShaderCodeTarget target, const InxPhyGpuModel &model,
                                           uint32_t worlds, float timestep, const ModelVector &gravity,
                                           const InxPhyGpuCollisionModel *collision,
                                           InxPhyGpuCollisionCapacity capacity, const InxPhyGpuContactSolver *solver,
                                           InxPhyGpuRayBatchLayout rayLayout, uint32_t bodyCommandCapacity,
                                           bool contactReports, uint32_t substeps, const InxPhyGpuStateHandoff &handoff,
                                           InxPhyGpuSleepSettings sleep,
                                           const std::vector<InxPhyGpuStepInitialWorld> &initialWorlds)
{
    return Build(host, target, model, worlds, timestep, gravity, collision, capacity, solver, rayLayout,
                 bodyCommandCapacity, contactReports, substeps, handoff, sleep, initialWorlds, nullptr);
}

PreparedInxPhyGpuStep InxPhyGpuStep::Build(rhi::ComputeHost &host, ShaderCodeTarget target, const InxPhyGpuModel &model,
                                           uint32_t worlds, float timestep, const ModelVector &gravity,
                                           const InxPhyGpuCollisionModel *collision,
                                           InxPhyGpuCollisionCapacity capacity, const InxPhyGpuContactSolver *solver,
                                           InxPhyGpuRayBatchLayout rayLayout, uint32_t bodyCommandCapacity,
                                           bool contactReports, uint32_t substeps, const InxPhyGpuStateHandoff &handoff,
                                           InxPhyGpuSleepSettings sleep,
                                           const std::vector<InxPhyGpuStepInitialWorld> &initialWorlds,
                                           std::vector<std::shared_ptr<rhi::ComputeKernel>> *programs)
{
    if (worlds == 0)
        throw std::invalid_argument("inxphygpu step requires a world");
    if (substeps == 0 || (substeps > 1 && bodyCommandCapacity == 0))
        throw std::invalid_argument("inxphygpu fixed substeps require a controlled step layout");

    const auto [nq, nv, nb, nj] = model.dimensions.state;
    if (!model.initial.velocities.empty() && model.initial.velocities.size() != nv)
        throw std::invalid_argument("inxphygpu initial velocities must match the model degrees of freedom");
    const bool independentScene = !initialWorlds.empty();
    if (independentScene && (initialWorlds.size() != worlds || bodyCommandCapacity == 0))
        throw std::invalid_argument("inxphygpu scene initial states require one row per controlled world");
    const auto nm = model.dimensions.layout[1];
    const auto ns = model.bodies.front().dofs[3];
    const auto branches = model.dimensions.layout[2];
    const auto packedMass = model.dimensions.layout[3];
    const auto worldWords = [worlds](uint64_t words) { return words * worlds; };
    StepBuilder b(host, target, worlds, independentScene ? &initialWorlds : nullptr, programs != nullptr);
    b.sharedConvexSource = handoff.sharedConvexSource;
    b.sharedConvexModel = handoff.sharedConvexModel;
    b.previousAvbdColors = &handoff.singleWorldAvbdColors;
    b.reusableScratchPorts = handoff.reusableScratchPorts.get();
    if (b.reusableScratchPorts) {
        b.scratchPortSlots.reserve(b.reusableScratchPorts->size());
        b.reusedPortInputs.reserve(b.reusableScratchPorts->size());
    }
    const uint32_t allWorldsEnabled = 1;
    b.worldSelection = b.Seed("fixedWorldSelection", 1, &allWorldsEnabled, worlds);
    const auto dimensions = b.Seed("model", 8, &model.dimensions, 1, BufferUsageFlags::Uniform);
    const auto sceneJointDescriptors =
        model.sceneJoints.empty() ? NoModelIndex : b.BindWorldTable("sceneJoints", model, &InxPhyGpuModel::sceneJoints);
    const uint32_t jointParameterStride = model.SceneJointParameterStride();
    uint32_t sceneJointParameters = NoModelIndex;
    if (jointParameterStride != 0u) {
        sceneJointParameters = b.SeedWorlds("sceneJointParameters", jointParameterStride, model.initial,
                                            &InxPhyGpuWorldInitialState::sceneJointParameters);
        auto &initial = b.initial.back().data;
        for (const auto &target : handoff.poseTargets) {
            if (target.world >= worlds || target.offset >= jointParameterStride)
                throw std::invalid_argument("inxphygpu pose target handoff exceeds its scene joint layout");
            const auto offset = (uint64_t{target.world} * jointParameterStride + target.offset) * sizeof(ModelWords);
            std::memcpy(initial.data() + offset, target.orientation.data(), sizeof(ModelWords));
        }
    }
    if (model.sceneJointReactions) {
        if (bodyCommandCapacity == 0 || sceneJointDescriptors == NoModelIndex)
            throw std::invalid_argument("Scene joint reactions require a controlled scene layout");
        b.sceneJointCount = model.sceneJoints[0][0];
        b.sceneJointState = b.SeedWorlds("sceneJointState", b.sceneJointCount, model.initial,
                                         &InxPhyGpuWorldInitialState::sceneJointState);
        b.sceneJointWatch = b.SeedWorlds("sceneJointWatch", b.sceneJointCount, model.initial,
                                         &InxPhyGpuWorldInitialState::sceneJointWatch);
        b.sceneJointReaction =
            b.Zero("sceneJointReaction", 8 * uint64_t{b.sceneJointCount} * worlds, BufferUsageFlags::TransferSource);
    }
    const bool multiple = substeps > 1;
    const float substepDt = timestep / static_cast<float>(substeps);
    const auto stepSizes = b.Seed("timestep", 1, &substepDt, worlds);
    const auto fixedSizes = multiple ? b.Seed("fixedTimestep", 1, &timestep, worlds) : stepSizes;
    uint32_t gravitySlot = NoModelIndex;
    const auto clocks = b.Seed("time", 1, nullptr, worlds);
    const auto positions = b.SeedWorlds("qpos", nq, model.initial, &InxPhyGpuWorldInitialState::positions);
    const auto velocities = b.SeedWorlds("qvel", nv, model.initial, &InxPhyGpuWorldInitialState::velocities);
    const auto applied = b.Seed("appliedForce", nv, nullptr, worlds);
    const bool sceneDynamics = !model.sceneBodyMotion.empty();
    const auto sceneMotion = sceneDynamics ? b.Shared("sceneBodyMotion", model.sceneBodyMotion) : NoModelIndex;
    const auto states = bodyCommandCapacity != 0
                            ? b.Slot(worldWords(20 * uint64_t{nb} + 4),
                                     BufferUsageFlags::TransferSource | BufferUsageFlags::TransferDestination)
                            : NoModelIndex;
    BodyControls controls;
    controls.worlds = worlds;
    std::optional<BodyControlSlots> controlSlots;
    bool hasArticulatedBodies = false;
    for (uint32_t index = 1; index < nb; ++index) {
        const auto &body = model.bodies[index];
        const auto independentJoint = body.dofs[1] == 0
                                          ? body.hierarchy[2] == 0
                                          : body.hierarchy[2] == 1 && model.joints[body.hierarchy[1]].indices[0] ==
                                                                          static_cast<uint32_t>(ModelJointType::Free);
        if (body.hierarchy[0] != 0 || !independentJoint)
            hasArticulatedBodies = true;
    }
    if (bodyCommandCapacity != 0) {
        controls.motion.resize(nb, Uncontrolled);
        for (uint32_t index = 1; index < nb; ++index) {
            const auto &body = model.bodies[index];
            const auto independentJoint =
                body.dofs[1] == 0 ? body.hierarchy[2] == 0
                                  : body.hierarchy[2] == 1 && model.joints[body.hierarchy[1]].indices[0] ==
                                                                  static_cast<uint32_t>(ModelJointType::Free);
            if (body.hierarchy[0] != 0 || !independentJoint) {
                controls.motion[index] = ArticulatedControl;
                continue;
            }
            if (body.dofs[1] != 0)
                controls.motion[index] = DynamicControl;
            else if (body.hierarchy[3] != NoModelIndex)
                controls.motion[index] = KinematicControl;
            else if (body.dofs[2] != 0)
                controls.motion[index] = StaticControl;
        }
        controlSlots = BindBodyControls(b, model, bodyCommandCapacity, multiple);
    }
    const bool allIndependentBodies = controlSlots && !hasArticulatedBodies;
    const bool hasGeometry = collision && model.dimensions.layout[0] != 0;
    const bool detectContacts = hasGeometry && collision->hasCandidatePairs;
    // The scene topology already rules out collision pairs, joints and locked axes.
    // Such a step has no constraint capacity to reject or roll back.
    const bool hasJointOrAxisConstraints = sceneJointDescriptors != NoModelIndex || !model.jointConstraints.empty() ||
                                           std::any_of(model.bodies.begin(), model.bodies.end(), [](const auto &body) {
                                               return body.dofs[1] != 0 && body.subtree[3] != 0;
                                           });
    const bool needsConstraintResponse = !independentScene || detectContacts || hasJointOrAxisConstraints;
    const uint32_t ccdImpactCapacity =
        detectContacts && solver && controlSlots
            ? InxPhyGpuCollisionCapacity::SceneImpactCapacity(model, capacity.ccdImpactScale)
            : 0u;
    const bool traceRays = rayLayout.raysPerWorld != 0;
    if (traceRays && model.dimensions.layout[0] != 0 && !collision)
        throw std::invalid_argument("inxphygpu rays require the compiled collision geometry");
    std::vector<ComputeWorkDispatch> rayDispatches;
    const bool publishedRaysEnabled = traceRays && controlSlots;
    std::optional<GeometrySlots> particleGeometry;
    std::optional<GeometrySlots> boundCollisionGeometry;
    uint32_t contactGeometryFrames = NoModelIndex;
    ComputeWorkDispatch publishedGeometry;
    BodyBoundsSlots publishedBodyBounds;
    std::optional<RaySlots> raySlots;
    std::optional<ContactSlots> contactSlots;
    std::optional<ContactResponse> response;
    uint32_t previousAcceleration = NoModelIndex;
    uint32_t sleepSpheres = NoModelIndex;
    constexpr uint32_t SleepSphereWordsPerBody = 3 * 4;
    const bool compactPreparation = independentScene && worlds > 1;
    const auto prepare = [&](std::string_view module, std::string_view entry, uint32_t jobs,
                             std::initializer_list<Use> uses, bool groups = false) {
        if (compactPreparation)
            b.AddAdmitted(module, entry, jobs, uses, groups);
        else
            b.Add(module, entry, jobs, uses, groups);
    };
    const auto preparationStorage = [&](std::string name, uint64_t words) {
        return compactPreparation ? b.Zero(std::move(name), worldWords(words)) : b.Slot(worldWords(words));
    };
    const bool hasPassiveGravity =
        controlSlots.has_value() || std::any_of(model.bodies.begin(), model.bodies.end(),
                                                [](const auto &body) { return body.subtreeMass[1] != 0.0f; });
    const bool hasArticulationDrive = model.articulationDriveOffset != NoModelIndex;
    const bool hasJointPassive = hasArticulationDrive || !model.jointSpring.empty() || !model.dofDamping.empty();
    const uint32_t maxStageStorageBuffers = host.device.GetCapabilities().limits.maxStorageBuffersPerStage;
    const bool canFuseIndependentDynamics =
        nv != 0 && allIndependentBodies && independentScene && !hasJointPassive && (sceneDynamics || nv <= 512) &&
        !model.massFactors.smallBlocks.empty() && model.massFactors.tiledBlocks.empty() &&
        model.massFactors.sparseBlockCount == 0 && maxStageStorageBuffers >= (20u + compactPreparation);
    const bool fuseKinematicsIntoDynamics =
        canFuseIndependentDynamics && !hasGeometry && nm == 0 && ns == 0 && branches <= nb;
    const auto kinematicsPass = b.dispatches.size();
    struct
    {
        uint32_t bodies, joints, leaves, pose, jointPose, mocap, staticPoses;
    } kinematics{};
    if (nv != 0 || hasGeometry || controlSlots) {
        auto &[bodies, joints, leaves, pose, jointPose, mocap, staticPoses] = kinematics;
        bodies =
            b.BindWorldTable("bodies", model, &InxPhyGpuModel::bodies, &b.worldBodiesVary, controlSlots.has_value());
        joints = b.Shared("joints", model.joints);
        leaves = b.Shared("branches", model.branches);
        mocap = nm == 0
                    ? b.Seed("kinematicPoses", 8, nullptr)
                    : b.SeedWorlds("kinematicPoses", nm, model.initial, &InxPhyGpuWorldInitialState::kinematicPoses);
        staticPoses = ns == 0
                          ? b.Seed("staticPoses", 8, nullptr)
                          : b.SeedWorlds("staticPoses", ns, model.initial, &InxPhyGpuWorldInitialState::staticPoses);
        std::vector<ModelPose> initialBodies(nb);
        pose = b.Seed("bodyPose", uint64_t{8} * nb, initialBodies.data(), worlds);
        jointPose = preparationStorage("jointPose", uint64_t{8} * nj);
        if (!fuseKinematicsIntoDynamics) {
            prepare("position", "kinematics_branch", branches,
                    {{0, dimensions, R},
                     {1, bodies, R},
                     {2, joints, R},
                     {3, positions, R},
                     {4, leaves, R},
                     {5, mocap, R},
                     {6, pose, RW},
                     {7, jointPose, W, nj != 0},
                     {13, staticPoses, R}});
        }
        if (hasGeometry) {
            if (collision->bounds.size() != model.dimensions.layout[0] || capacity.candidatesPerWorld == 0 ||
                capacity.contactsPerWorld == 0)
                throw std::invalid_argument("inxphygpu collision requires geometry rows and nonzero stream capacities");
            const auto geometry = BindGeometry(b, model, *collision, traceRays || controlSlots);
            boundCollisionGeometry = geometry;
            contactGeometryFrames = geometry.frames;
            if (controlSlots)
                particleGeometry = geometry;
            if (traceRays) {
                const bool deferPublishedRayBvh = publishedRaysEnabled && !programs;
                if (!publishedRaysEnabled) {
                    if (branches != 0) {
                        if (fuseKinematicsIntoDynamics) {
                            rayDispatches.push_back(b.Dispatch("position", "kinematics_branch", branches,
                                                               {{0, dimensions, R},
                                                                {1, bodies, R},
                                                                {2, joints, R},
                                                                {3, positions, R},
                                                                {4, leaves, R},
                                                                {5, mocap, R},
                                                                {6, pose, RW},
                                                                {7, jointPose, W, nj != 0},
                                                                {13, staticPoses, R}}));
                        } else {
                            rayDispatches.push_back(b.dispatches[kinematicsPass]);
                        }
                    }
                    rayDispatches.push_back(b.Dispatch("position", "geom_local_to_global", model.dimensions.layout[0],
                                                       {{0, dimensions, R},
                                                        {6, pose, R},
                                                        {9, geometry.geometries, R},
                                                        {10, geometry.frames, W, true}}));
                }
                raySlots = deferPublishedRayBvh ? AddPublishedQuerySlots(b, model, *collision, geometry, rayLayout)
                                                : AddRayWork(b, model, *collision, geometry, rayLayout, rayDispatches,
                                                             publishedRaysEnabled);
                if (publishedRaysEnabled) {
                    publishedGeometry =
                        b.Dispatch("position", "published_geom_local_to_global", model.dimensions.layout[0],
                                   {{9, geometry.geometries, R},
                                    {10, geometry.frames, W, true},
                                    {11, states, R},
                                    {12, raySlots->settings, R}});
                    std::vector<uint32_t> rows;
                    for (uint32_t row = 1; row < nb; ++row)
                        if (controls.motion[row] == DynamicControl || controls.motion[row] == KinematicControl ||
                            controls.motion[row] == ArticulatedControl)
                            rows.push_back(row);
                    publishedBodyBounds =
                        AddPublishedBodyBounds(b, geometry, raySlots->metadata, nb, model.geometries, std::move(rows));
                }
            }
            const auto prediction = solver && allIndependentBodies && nv != 0 && collision->triangleMeshes
                                        ? CollisionPredictionInputs{bodies, velocities, stepSizes,
                                                                    controlSlots->prescribed, controlSlots->fixedSteps}
                                        : CollisionPredictionInputs{};
            contactSlots = detectContacts ? AddCollision(b, model, *collision, dimensions, pose, geometry, capacity,
                                                         solver ? solver->minimumRestitutionSpeed : 0.0f, prediction)
                                          : BindEmptyContactStream(b);
        }
    }
    const bool solveWithoutGeometry = !hasGeometry && solver && nv != 0 && hasJointOrAxisConstraints;
    if (!hasGeometry && (traceRays || controlSlots || solveWithoutGeometry)) {
        const InxPhyGpuCollisionModel empty;
        const auto geometry = BindGeometry(b, model, empty, true);
        if (solveWithoutGeometry) {
            contactGeometryFrames = geometry.frames;
            contactSlots = BindEmptyContactStream(b);
        }
        if (traceRays)
            raySlots = AddRayWork(b, model, empty, geometry, rayLayout, rayDispatches, publishedRaysEnabled);
        if (controlSlots)
            particleGeometry = geometry;
    }
    const auto collisionPasses = b.dispatches.size();
    if (nv != 0) {
        const auto &[bodies, joints, leaves, pose, jointPose, mocap, staticPoses] = kinematics;
        const auto dofs = b.Shared("dofs", model.dofs);
        const auto gravities = gravitySlot = b.Seed("gravity", 4, &gravity, worlds);
        const auto zeroForce = b.Seed("zeroForce", nv, nullptr, worlds);
        const auto inertialFrame = preparationStorage("inertialFrames", uint64_t{16} * nb);
        const auto subtreeCom = b.Seed("subtreeCom", uint64_t{4} * nb, nullptr, worlds);
        const auto inertia =
            canFuseIndependentDynamics ? NoModelIndex : preparationStorage("bodyInertia", uint64_t{12} * nb);
        const auto centeredDof = preparationStorage("centeredDof", uint64_t{8} * nv);
        const auto mass = preparationStorage("massMatrix", packedMass);
        const auto bodyVelocity = preparationStorage("bodyVelocity", uint64_t{8} * nb);
        const auto centeredDofDot =
            canFuseIndependentDynamics ? NoModelIndex : preparationStorage("centeredDofDerivative", uint64_t{8} * nv);
        const auto force = preparationStorage("smoothForce", nv);
        const auto solved = b.Seed("acceleration", nv, nullptr, worlds);
        previousAcceleration = (contactSlots && solver) || controlSlots ? b.Zero("previousAcceleration", worldWords(nv))
                                                                        : b.Slot(worldWords(nv));

        const auto &factor = model.massFactors;
        const auto layout = b.Seed("factorLayout", 4, &factor.layout);
        const auto factors = b.Seed("factors", factor.layout[0], nullptr, worlds);
        const auto inverse = !factor.smallBlocks.empty() || factor.sparseBlockCount != 0
                                 ? b.Seed("inverseDiagonal", nv, nullptr, worlds)
                                 : factors; // Tiled blocks read only the packed factors.
        if (canFuseIndependentDynamics) {
            std::vector<uint32_t> bodyFactorMap(nb, NoModelIndex);
            for (const auto &blk : factor.smallBlocks)
                bodyFactorMap[model.dofs[blk[0]].indices[0]] = blk[2];
            const auto factorOffsets = b.Shared("bodyFactorOffsets", bodyFactorMap);
            std::vector<Use> fusedUses{{0, dimensions, R},
                                       {1, layout, R},
                                       {9, dofs, R},
                                       {11, factors, W},
                                       {14, solved, W},
                                       {23, bodies, R},
                                       {25, velocities, R},
                                       {28, force, W, true},
                                       {30, factorOffsets, R},
                                       {34, subtreeCom, W, true},
                                       {35, centeredDof, W, true},
                                       {36, mass, W, true},
                                       {37, bodyVelocity, W, true},
                                       {38, gravities, R},
                                       {39, controlSlots->force, R},
                                       {40, applied, R},
                                       {41, inertialFrame, W, true}};
            if (fuseKinematicsIntoDynamics) {
                fusedUses.push_back({31, pose, W, true});
                fusedUses.push_back({32, joints, R});
                fusedUses.push_back({33, positions, R});
            } else {
                fusedUses.push_back({24, pose, R});
            }
            if (sceneDynamics) {
                fusedUses.push_back({26, stepSizes, R});
                fusedUses.push_back({27, sceneMotion, R});
            }
            const auto *fusedEntry = IndependentDynamicsEntry(fuseKinematicsIntoDynamics, sceneDynamics);
            if (compactPreparation)
                b.dispatches.push_back(b.BindAdmitted("mass_solve", fusedEntry, nb, fusedUses));
            else
                b.dispatches.push_back(b.Bind("mass_solve", fusedEntry, nb, fusedUses));
        } else {
            if (allIndependentBodies) {
                // Each free body owns its inertia, basis and mass block.
                prepare("inertia", "prepare_independent_body_mass", nb,
                        {{0, dimensions, R},
                         {1, bodies, R},
                         {3, subtreeCom, W, true},
                         {4, inertia, W, true},
                         {6, pose, R},
                         {8, centeredDof, W, true},
                         {10, dofs, R},
                         {11, mass, W, true},
                         {12, inertialFrame, W, true}});
            } else {
                prepare("position", "body_inertial_frames", nb,
                        {{0, dimensions, R}, {1, bodies, R}, {6, pose, R}, {8, inertialFrame, W, true}});
                prepare("inertia", "subtree_com", nb,
                        {{0, dimensions, R}, {1, bodies, R}, {2, inertialFrame, R}, {3, subtreeCom, W}});
                prepare("inertia", "cinert", nb,
                        {{0, dimensions, R},
                         {1, bodies, R},
                         {2, inertialFrame, R},
                         {3, subtreeCom, R},
                         {4, inertia, W, true}});
                if (nj != 0)
                    prepare("inertia", "cdof", nj,
                            {{0, dimensions, R},
                             {1, bodies, R},
                             {3, subtreeCom, R},
                             {5, joints, R},
                             {6, pose, R},
                             {7, jointPose, R},
                             {8, centeredDof, W, true}});
                prepare("inertia", "assemble_mass", nb,
                        {{0, dimensions, R},
                         {1, bodies, R},
                         {4, inertia, R},
                         {8, centeredDof, R},
                         {10, dofs, R},
                         {11, mass, W, true}});
            }
            auto passiveForce = zeroForce;
            if (hasPassiveGravity) {
                passiveForce = preparationStorage("passiveGravityCompensation", nv);
                prepare("wrench", "project_passive_gravity_compensation", nv,
                        {{0, dimensions, R},
                         {1, bodies, R},
                         {2, inertialFrame, R},
                         {3, subtreeCom, R},
                         {4, gravities, R},
                         {7, dofs, R},
                         {8, centeredDof, R},
                         {12, passiveForce, W, true}});
            }
            if (hasJointPassive && nj != 0) {
                if (passiveForce == zeroForce)
                    passiveForce = b.Zero("jointPassiveForce", worldWords(nv));
                std::vector<Use> bindings{{0, dimensions, R},
                                          {1, joints, R},
                                          {5, positions, R},
                                          {6, velocities, R},
                                          {7, passiveForce, hasPassiveGravity ? RW : W, !hasPassiveGravity}};
                std::string_view entry;
                if (hasArticulationDrive) {
                    const ModelWords layout{model.articulationDriveOffset, jointParameterStride, 0u, 0u};
                    const auto layoutSlot = b.Seed("articulationDriveLayout", 4, &layout, 1, BufferUsageFlags::Uniform);
                    bindings.insert(bindings.end(), {{15, sceneJointParameters, R}, {16, layoutSlot, R}});
                    entry = hasPassiveGravity ? "articulation_passive_force_additive" : "articulation_passive_force";
                } else {
                    std::vector<ModelVector> springs = model.jointSpring;
                    springs.resize(nj);
                    std::vector<ModelVector> dampings = model.dofDamping;
                    dampings.resize(nv);
                    std::vector<float> refs =
                        model.springReference.empty() ? model.initial.positions : model.springReference;
                    refs.resize(std::max(1u, nq));
                    const auto springSlot = b.Shared("jointSpring", springs);
                    const auto dampSlot = b.Shared("dofDamping", dampings);
                    const auto refSlot = b.Shared("springReference", refs);
                    bindings.insert(bindings.end(), {{2, springSlot, R}, {3, dampSlot, R}, {4, refSlot, R}});
                    entry = hasPassiveGravity ? "joint_passive_force_additive" : "joint_passive_force";
                }
                b.dispatches.push_back(b.Bind("passive", entry, nj, bindings));
            }
            if (allIndependentBodies) {
                prepare("bias", "prepare_independent_smooth_force", nb,
                        {{0, dimensions, R},
                         {1, bodies, R},
                         {4, velocities, R},
                         {5, centeredDof, R},
                         {6, centeredDofDot, W, true},
                         {7, bodyVelocity, W, true},
                         {8, gravities, R},
                         {10, inertia, R},
                         {12, passiveForce, R},
                         {13, controlSlots->force, R},
                         {14, applied, R},
                         {15, force, W, true}});
            } else {
                const auto biasAcceleration = preparationStorage("biasAcceleration", uint64_t{8} * nb);
                const auto bodyForce = preparationStorage("biasBodyForce", uint64_t{8} * nb);
                if (branches != 0) {
                    prepare("bias", "comvel_branch", branches,
                            {{0, dimensions, R},
                             {1, bodies, R},
                             {2, joints, R},
                             {3, leaves, R},
                             {4, velocities, R},
                             {5, centeredDof, R},
                             {6, centeredDofDot, W, true},
                             {7, bodyVelocity, W, true}});
                    prepare("bias", "bias_acceleration_branch", branches,
                            {{0, dimensions, R},
                             {1, bodies, R},
                             {3, leaves, R},
                             {4, velocities, R},
                             {6, centeredDofDot, R},
                             {8, gravities, R},
                             {9, biasAcceleration, W, true}});
                }
                prepare("bias", "bias_force_body", nb,
                        {{0, dimensions, R},
                         {7, bodyVelocity, R},
                         {9, biasAcceleration, R},
                         {10, inertia, R},
                         {11, bodyForce, W, true}});
                prepare("acceleration", "assemble_smooth_force", nb,
                        {{0, dimensions, R},
                         {1, passiveForce, R},
                         {2, bodyForce, R},
                         {3, controlSlots ? controlSlots->force : zeroForce, R},
                         {4, applied, R},
                         {5, force, W, true},
                         {6, bodies, R},
                         {12, centeredDof, R}});
            }

            constexpr uint32_t FusedSceneMassBindings = 13;
            const bool fuseSceneMass = sceneDynamics && allIndependentBodies && !factor.smallBlocks.empty() &&
                                       factor.tiledBlocks.empty() && factor.sparseBlockCount == 0 &&
                                       maxStageStorageBuffers >= FusedSceneMassBindings + compactPreparation;
            if (!factor.smallBlocks.empty()) {
                const auto small = b.Shared("smallMassBlocks", factor.smallBlocks);
                const auto count = static_cast<uint32_t>(factor.smallBlocks.size());
                if (fuseSceneMass)
                    prepare("mass_solve", "factor_solve_and_damp_scene_mass", count,
                            {{0, dimensions, R},
                             {1, layout, R},
                             {2, small, R},
                             {9, dofs, R},
                             {10, mass, R},
                             {11, factors, W},
                             {14, solved, W},
                             {23, bodies, R},
                             {24, pose, R},
                             {25, velocities, R},
                             {26, stepSizes, R},
                             {27, sceneMotion, R},
                             {28, force, RW}});
                else
                    prepare("mass_solve", "factor_and_solve_small_mass", count,
                            {{0, dimensions, R},
                             {1, layout, R},
                             {2, small, R},
                             {9, dofs, R},
                             {10, mass, R},
                             {11, factors, W},
                             {12, inverse, W},
                             {13, force, R},
                             {14, solved, W}});
            }
            if (!factor.tiledBlocks.empty()) {
                const auto tiled = b.Shared("tiledMassBlocks", factor.tiledBlocks);
                const auto elements = b.Shared("massTileElements", factor.tileElements);
                const auto count = static_cast<uint32_t>(factor.tiledBlocks.size());
                prepare("mass_solve", "factor_and_solve_tiled_mass", count,
                        {{0, dimensions, R},
                         {1, layout, R},
                         {3, tiled, R},
                         {4, elements, R},
                         {10, mass, R},
                         {11, factors, W},
                         {13, force, R},
                         {14, solved, W}},
                        true);
            }
            if (factor.sparseBlockCount != 0) {
                const auto sparse = b.Shared("sparseMassTopology", factor.sparseTopology);
                prepare("mass_solve", "factor_sparse_mass", factor.sparseBlockCount,
                        {{0, dimensions, R},
                         {1, layout, R},
                         {5, sparse, R},
                         {9, dofs, R},
                         {10, mass, R},
                         {11, factors, W},
                         {12, inverse, W}},
                        true);
                prepare("mass_solve", "solve_sparse_mass", factor.sparseBlockCount,
                        {{0, dimensions, R},
                         {1, layout, R},
                         {5, sparse, R},
                         {9, dofs, R},
                         {11, factors, R},
                         {12, inverse, R},
                         {13, force, R},
                         {14, solved, W}},
                        true);
            }
            if (sceneDynamics && !fuseSceneMass)
                prepare("acceleration", "damp_scene_free_motion", nb,
                        {{0, dimensions, R},
                         {5, force, RW},
                         {6, bodies, R},
                         {7, pose, R},
                         {8, velocities, R},
                         {9, solved, RW},
                         {10, stepSizes, R},
                         {11, sceneMotion, R}});
        }
        const ContactDynamics dynamics{dofs,
                                       bodies,
                                       pose,
                                       centeredDof,
                                       subtreeCom,
                                       velocities,
                                       mass,
                                       force,
                                       solved,
                                       previousAcceleration,
                                       dimensions,
                                       controlSlots ? controlSlots->fixedSteps : NoModelIndex,
                                       controlSlots && (nm != 0 || ns != 0) ? controlSlots->prescribed : NoModelIndex,
                                       bodyVelocity,
                                       positions,
                                       joints,
                                       sceneDynamics ? sceneMotion : NoModelIndex,
                                       contactGeometryFrames};
        const auto groups = controlSlots ? b.Zero("sceneWakeGroups", worldWords(6 * uint64_t{nb})) : NoModelIndex;
        const SceneWakeWork wake{controlSlots ? &*controlSlots : nullptr, groups, applied, sleep, gravitySlot};
        std::optional<SceneCcdSlots> ccd;
        if (ccdImpactCapacity != 0)
            ccd = PrepareSceneContinuousCollision(b, model, *collision, *solver, ccdImpactCapacity, positions);
        SweptContactReports swept;
        if (contactSlots && solver && needsConstraintResponse) {
            if (ccdImpactCapacity != 0 && contactReports) {
                const auto records = uint64_t{ccdImpactCapacity} + 1;
                swept = {b.Zero("sweptContactReports", worldWords(24 * records)), ccdImpactCapacity};
            }
            response = AddContactResponse(b, model, *contactSlots, capacity, *solver, substepDt, dynamics, factors,
                                          inverse, contactReports, substeps, host.device.GetCapabilities().limits, wake,
                                          sceneJointDescriptors, sceneJointParameters, swept, independentScene,
                                          hasArticulatedBodies);
        } else if (controlSlots) {
            AddSceneWakeWork(b, model, dynamics, wake);
        }
        const auto acceleration = response ? response->acceleration : solved;
        const bool useSceneFreeAdvance = sceneDynamics && !hasArticulatedBodies;
        if (!useSceneFreeAdvance) {
            std::vector<Use> integrateVelocity{{0, dimensions, R},
                                               {2, stepSizes, R},
                                               {3, acceleration, R},
                                               {4, velocities, RW},
                                               {6, previousAcceleration, W, !response},
                                               {8, acceleration, R}};
            if (response)
                integrateVelocity.push_back({15, response->status, R});
            if (controlSlots) {
                integrateVelocity.push_back({9, dofs, R});
                integrateVelocity.push_back({19, controlSlots->activity, R});
            }
            const auto *entry = controlSlots
                                    ? (response ? "advance_controlled_contact_velocity" : "advance_controlled_velocity")
                                    : (response ? "advance_contact_velocity" : "advance_velocity");
            b.dispatches.push_back(controlSlots ? b.BindSelected("euler", entry, nv, std::move(integrateVelocity))
                                                : b.Bind("euler", entry, nv, integrateVelocity));
        }
        if (nj != 0) {
            std::vector<Use> integratePosition{{0, dimensions, R},
                                               {1, joints, R},
                                               {2, stepSizes, R},
                                               {4, velocities, useSceneFreeAdvance ? RW : R},
                                               {5, positions, RW}};
            if (useSceneFreeAdvance) {
                if (response && response->solvedSceneDisplacement != NoModelIndex)
                    integratePosition.push_back({26, response->solvedSceneDisplacement, R});
                else
                    integratePosition.push_back({3, acceleration, R});
                integratePosition.push_back({6, previousAcceleration, W, !response});
                integratePosition.push_back({17, bodies, R});
                integratePosition.push_back({18, sceneMotion, R});
            }
            using Entries = std::array<const char *, 2>;
            const std::array<Entries, 4> positionEntries{{
                {"advance_position", "advance_contact_position"},
                {"advance_scene_position", "advance_scene_contact_position"},
                {"advance_controlled_position", "advance_controlled_contact_position"},
                {"advance_controlled_scene_position", "advance_controlled_scene_contact_position"},
            }};
            if (controlSlots)
                integratePosition.push_back({19, controlSlots->activity, R});
            if (response)
                integratePosition.push_back({15, response->status, R});
            const auto *entry =
                response && response->solvedSceneDisplacement != NoModelIndex
                    ? (controlSlots ? "advance_controlled_avbd_scene_contact_position"
                                    : "advance_avbd_scene_contact_position")
                    : positionEntries[2 * controlSlots.has_value() + useSceneFreeAdvance][response.has_value()];
            b.dispatches.push_back(controlSlots ? b.BindSelected("euler", entry, nj, std::move(integratePosition))
                                                : b.Bind("euler", entry, nj, integratePosition));
        }
        if (ccd)
            AddSceneContinuousCollision(b, model, *collision, *particleGeometry, *contactSlots, stepSizes, *ccd, bodies,
                                        pose, positions, velocities, previousAcceleration, response->status,
                                        *controlSlots, swept.slot);
        // The current substep, including CCD, uses the intact joint's filter.
        // Accept its reaction and break only after its final status is known;
        // subsequent substeps observe the new numerical lifetime.
        if (response && response->captureJointReactions.kernel)
            b.dispatches.push_back(std::move(response->captureJointReactions));
        if (response && response->historyPublication.rows.kernel) {
            auto &history = response->historyPublication;
            if (ccd)
                b.Add("contact_avbd_dual", "avbd_gate_history_after_ccd", 1,
                      {{15, history.acceptedRows, RW}, {16, response->status, R}});
            b.dispatches.push_back(std::move(history.rows));
            b.dispatches.push_back(std::move(history.header));
        }
        if (controlSlots) {
            if (!std::isfinite(sleep.quietTime) || sleep.quietTime <= 0.0f || !std::isfinite(sleep.pointVelocity) ||
                sleep.pointVelocity < 0.0f)
                throw std::invalid_argument("inxphygpu sleep requires positive quiet time and nonnegative point speed");
            const float parameters[4]{sleep.quietTime, sleep.pointVelocity, static_cast<float>(substeps), 0.0f};
            const auto settings = b.Seed("sceneSleepSettings", 4, parameters, worlds);
            sleepSpheres = b.Zero("sceneSleepSpheres", worldWords(SleepSphereWordsPerBody * uint64_t{nb}));
            std::vector<Use> measure{{2, groups, RW},
                                     {5, applied, R},
                                     {27, dimensions, R},
                                     {28, bodies, R},
                                     {29, controlSlots->fixedSteps, R},
                                     {34, controlSlots->activity, RW},
                                     {35, settings, R},
                                     {36, controlSlots->force, R},
                                     {37, stepSizes, R},
                                     {38, positions, R},
                                     {39, joints, R},
                                     {41, sleepSpheres, RW}};
            // The fused dispatch adds velocities, warmstart, the world selector and optional rejection status.
            const auto compactBindings = measure.size() + 3 + response.has_value();
            constexpr uint32_t CompactSleepRows = 2 * CompactSceneActivityWidth;
            const bool hasContactSleepVeto = response && response->detectContacts && contactSlots;
            if (!hasContactSleepVeto && nb <= CompactSleepRows &&
                compactBindings <= host.device.GetCapabilities().limits.maxStorageBuffersPerStage) {
                measure.insert(measure.end(), {{3, velocities, RW}, {22, previousAcceleration, RW}});
                if (response)
                    measure.push_back({33, response->status, R});
                const auto *entry = response ? "update_compact_scene_contact_sleep" : "update_compact_scene_sleep";
                b.dispatches.push_back(b.BindSelected("sleep", entry, 1, std::move(measure), true));
            } else {
                b.dispatches.push_back(b.BindSelected("sleep", "measure_scene_quiet", nb, std::move(measure)));
                if (hasContactSleepVeto) {
                    std::vector<Use> veto{{2, groups, RW},
                                          {9, contactSlots->records, R},
                                          {10, contactSlots->counts, R},
                                          {11, response->settings, R},
                                          {12, response->topology, R},
                                          {27, dimensions, R},
                                          {28, bodies, R},
                                          {29, controlSlots->fixedSteps, R},
                                          {30, controlSlots->prescribed, R},
                                          {34, controlSlots->activity, R}};
                    if (response->contactWakeWork.grids != NoModelIndex) {
                        veto.push_back({44, response->contactWakeWork.offsets, R});
                        auto pass = b.Bind("sleep", "veto_tiled_scene_contact_sleep", 1, veto);
                        SetContactWorkGrid(pass, response->contactWakeWork, ContactWakeWork);
                        b.dispatches.push_back(std::move(pass));
                    } else {
                        b.dispatches.push_back(b.BindSelected("sleep", "veto_scene_contact_sleep",
                                                              capacity.contactsPerWorld, std::move(veto)));
                    }
                    if (gravitySlot != NoModelIndex) {
                        std::vector<Use> upward{{2, groups, RW},
                                                {9, contactSlots->records, R},
                                                {10, contactSlots->counts, R},
                                                {11, response->settings, R},
                                                {12, response->topology, R},
                                                {27, dimensions, R},
                                                {34, controlSlots->activity, R},
                                                {35, settings, R},
                                                {42, gravitySlot, R}};
                        if (response->contactWakeWork.grids != NoModelIndex) {
                            upward.push_back({44, response->contactWakeWork.offsets, R});
                            for (uint32_t pass = 0; pass < 3; ++pass) {
                                auto d = b.Bind("sleep", "propagate_tiled_upward_sleep_veto", 1, upward);
                                SetContactWorkGrid(d, response->contactWakeWork, ContactWakeWork);
                                b.dispatches.push_back(std::move(d));
                            }
                        } else {
                            for (uint32_t pass = 0; pass < 3; ++pass)
                                b.dispatches.push_back(b.BindSelected("sleep", "propagate_scene_upward_sleep_veto",
                                                                      capacity.contactsPerWorld, upward));
                        }
                    }
                }
                std::vector<Use> finish{{2, groups, RW},     {3, velocities, RW}, {22, previousAcceleration, RW},
                                        {27, dimensions, R}, {28, bodies, R},     {34, controlSlots->activity, RW},
                                        {35, settings, R}};
                if (response)
                    finish.push_back({33, response->status, R});
                const auto *entry = response ? "finish_scene_contact_sleep" : "finish_scene_sleep";
                b.dispatches.push_back(b.BindSelected("sleep", entry, nb, std::move(finish)));
            }
        }
    }
    std::vector<Use> clockUses{{2, fixedSizes, R}, {7, clocks, RW}};
    if (response)
        clockUses.push_back({15, response->status, R});
    if (controlSlots)
        clockUses.push_back({16, controlSlots->fixedSteps, RW});
    const auto *clockEntry = response ? (controlSlots ? "advance_contact_controlled_time" : "advance_contact_time")
                                      : (controlSlots ? "advance_controlled_time" : "advance_time");
    auto clock = controlSlots ? b.BindSelected("euler", clockEntry, 1, std::move(clockUses))
                              : b.Bind("euler", clockEntry, 1, clockUses);
    if (!multiple)
        b.dispatches.push_back(std::move(clock));

    std::vector<ComputeWorkDispatch> begin;
    ComputeWorkDispatch advance, restore, continuingCheckpoint, drive, advanceKinematics, restoreKinematics,
        jointCheckpoint, restoreJointReactions;
    if (multiple) {
        const auto place = controlSlots->fixedSteps;
        begin.push_back(b.Dispatch("fixed_substeps", "begin_substeps", 1, {{5, place, RW}}));
        begin.back().groupCountY = 1;
        advance = b.Dispatch("fixed_substeps", "advance_substep", 1, {{5, place, RW}});
        advance.groupCountY = 1;
    }
    if (response && response->historyPublication.begin.kernel)
        begin.push_back(std::move(response->historyPublication.begin));
    if (controlSlots && nm != 0) {
        const auto bodies = kinematics.bodies;
        const auto poses = kinematics.mocap;
        const auto motion = controlSlots->prescribed;
        std::vector<uint32_t> rows(uint64_t{nm} + 1);
        rows[0] = substeps;
        for (uint32_t body = 1; body < nb; ++body) {
            const auto row = model.bodies[body].hierarchy[3];
            if (row != NoModelIndex)
                rows[row + 1] = body;
        }
        const auto source = b.Shared("kinematicBodyRows", rows);
        const auto initial = b.AdmittedScratch("kinematicCheckpoint", worldWords(20 * uint64_t{nm}));
        begin.push_back(b.BindAdmitted("body_controls", "checkpoint_kinematic_state", nm,
                                       {{0, dimensions, R},
                                        {1, bodies, R},
                                        {7, poses, R},
                                        {12, motion, RW},
                                        {33, initial, W, true},
                                        {FixedWorldBinding, b.worldSelection, R}}));
        advanceKinematics = b.BindAdmitted("body_controls", "advance_kinematic_velocity", nm,
                                           {{0, dimensions, R},
                                            {1, bodies, R},
                                            {7, poses, W},
                                            {12, motion, RW},
                                            {15, controlSlots->fixedSteps, R},
                                            {22, fixedSizes, R},
                                            {32, source, R},
                                            {33, initial, R},
                                            {FixedWorldBinding, b.worldSelection, R}});
        if (response)
            restoreKinematics = b.BindAdmitted("body_controls", "restore_rejected_kinematic_state", nm,
                                               {{0, dimensions, R},
                                                {1, bodies, R},
                                                {7, poses, W},
                                                {10, response->status, R},
                                                {12, motion, W},
                                                {33, initial, R}});
    }

    uint32_t fixedStatusSlot = NoModelIndex, fixedWindowStarts = NoModelIndex;
    if (response && controlSlots) {
        const auto previousActivity = b.Slot(worldWords(4 * uint64_t{nb}));
        const auto previousSleepSpheres = b.Slot(worldWords(SleepSphereWordsPerBody * uint64_t{nb}));
        const auto activity = controlSlots->activity;
        fixedStatusSlot = b.Slot(3, BufferUsageFlags::TransferSource);
        fixedWindowStarts = b.Slot(worlds);
        std::vector<Use> checkpoint{{0, dimensions, R},
                                    {9, activity, R},
                                    {10, previousActivity, W, true},
                                    {13, sleepSpheres, R},
                                    {14, previousSleepSpheres, W, true}};
        std::vector<Use> rollback{{0, dimensions, R},        {6, response->status, R}, {9, activity, RW},
                                  {10, previousActivity, R}, {13, sleepSpheres, W},    {14, previousSleepSpheres, R}};
        const bool includeMotion = multiple || ccdImpactCapacity != 0;
        uint32_t rows = nb;
        if (includeMotion) {
            const auto width = uint64_t{nq} + 2 * uint64_t{nv};
            if (worldWords(width) > UINT32_MAX)
                throw std::length_error("inxphygpu fixed step checkpoint exceeds the device address range");
            const auto previousMotion = b.AdmittedScratch("fixedStepCheckpoint", worldWords(width));
            rows = std::max(nb, static_cast<uint32_t>(width));
            checkpoint.insert(checkpoint.end(), {{1, positions, R},
                                                 {2, velocities, R},
                                                 {3, previousAcceleration, R},
                                                 {4, previousMotion, W, worlds == 1}});
            rollback.insert(
                rollback.end(),
                {{1, positions, W}, {2, velocities, W}, {3, previousAcceleration, W}, {4, previousMotion, R}});
        }
        continuingCheckpoint = b.BindAdmitted("fixed_substeps",
                                              includeMotion ? "checkpoint_next_scene_fixed_motion"
                                                            : "checkpoint_next_scene_fixed_activity",
                                              rows, checkpoint);
        checkpoint.insert(checkpoint.end(), {{5, controlSlots->fixedSteps, R},
                                             {6, response->status, W},
                                             {11, fixedStatusSlot, W, true},
                                             {12, fixedWindowStarts, W, true}});
        if (includeMotion)
            checkpoint.push_back({FixedWorldBinding, b.worldSelection, R});
        begin.push_back(b.Bind("fixed_substeps",
                               includeMotion ? "checkpoint_scene_fixed_motion" : "checkpoint_scene_fixed_activity",
                               rows, checkpoint));
        restore = b.BindAdmitted("fixed_substeps",
                                 includeMotion ? "restore_scene_fixed_motion" : "restore_scene_fixed_activity", rows,
                                 rollback);
    }
    ComputeWorkDispatch applyCommands, editCommands, finishCommands, deviceMotion, deviceImpulse, publishBodies,
        publishBodiesWithStatus, clearResetWarmstart;
    if (b.sceneJointState != NoModelIndex) {
        const auto savedState = b.Zero("sceneJointPreviousState", worldWords(4 * uint64_t{b.sceneJointCount}));
        const auto savedReaction = b.Zero("sceneJointPreviousReaction", worldWords(8 * uint64_t{b.sceneJointCount}));
        const ModelWords layout{b.sceneJointCount, 0u, worlds, substeps};
        const auto config = b.Seed("sceneJointCheckpointLayout", 4, &layout, 1, BufferUsageFlags::Uniform);
        jointCheckpoint = b.BindAdmitted("scene_joint_reactions", "checkpoint_scene_joint_reactions", b.sceneJointCount,
                                         {{4, savedState, W},
                                          {5, savedReaction, W},
                                          {6, config, R},
                                          {50, b.sceneJointState, RW},
                                          {54, b.sceneJointReaction, RW}});
        restoreJointReactions =
            b.BindAdmitted("scene_joint_reactions", "restore_scene_joint_reactions", b.sceneJointCount,
                           {{2, response->status, R},
                            {4, savedState, R},
                            {5, savedReaction, R},
                            {6, config, R},
                            {50, b.sceneJointState, W},
                            {54, b.sceneJointReaction, W}});
        // Keep the existing final body checkpoint in place for continuing windows.
        begin.insert(begin.end() - 1, jointCheckpoint);
    }
    auto planWorlds = b.PrepareWorldRows(detectContacts ? contactSlots->candidateCounts : NoModelIndex);
    const auto firstBodyPublication = b.initialize.size();
    if (controlSlots) {
        const auto &[spans, commands, force, saved, prescribed, fixedSteps, activity, pending] = *controlSlots;
        const auto &[bodies, joints, leaves, pose, jointPose, mocap, staticPoses] = kinematics;
        std::vector<Use> commandBindings{{0, dimensions, R},  {34, bodies, RW},      {2, joints, R},
                                         {3, spans, R},       {4, commands, R},      {5, positions, RW},
                                         {6, velocities, RW}, {7, mocap, RW},        {12, prescribed, RW},
                                         {15, fixedSteps, R}, {16, staticPoses, RW}, {23, activity, RW}};
        if (sceneDynamics)
            commandBindings.push_back({21, sceneMotion, R});
        commandBindings.push_back({24, pending, RW});
        editCommands = b.Bind("body_controls", sceneDynamics ? "edit_scene_body_state" : "edit_body_state",
                              bodyCommandCapacity, commandBindings);
        commandBindings.back().access = R;
        commandBindings.insert(commandBindings.end(), {{8, force, RW}, {11, saved, W}, {22, fixedSizes, R}});
        applyCommands = b.Bind("body_controls", sceneDynamics ? "apply_scene_body_commands" : "apply_body_commands",
                               bodyCommandCapacity, commandBindings);
        if (nv != 0)
            clearResetWarmstart = b.Dispatch(
                "body_controls", "clear_reset_warmstart", bodyCommandCapacity,
                {{0, dimensions, R}, {1, bodies, R}, {3, spans, R}, {4, commands, R}, {28, previousAcceleration, RW}});
        deviceImpulse = b.Dispatch("body_controls", "apply_device_body_impulses", 1,
                                   {{0, dimensions, R},
                                    {1, bodies, R},
                                    {2, joints, R},
                                    {5, positions, R},
                                    {6, velocities, RW},
                                    {23, activity, RW},
                                    {29, spans, R},
                                    {30, commands, R}});
        deviceMotion = b.Dispatch("body_controls", "gather_device_body_motion", 1,
                                  {{0, dimensions, R},
                                   {1, bodies, R},
                                   {2, joints, R},
                                   {5, positions, R},
                                   {6, velocities, R},
                                   {23, activity, RW},
                                   {29, spans, R},
                                   {31, saved, W}});
        if (multiple)
            drive = b.Dispatch("body_controls", "advance_commanded_substep", bodyCommandCapacity,
                               {{0, dimensions, R},
                                {1, bodies, R},
                                {2, joints, R},
                                {3, spans, R},
                                {5, positions, R},
                                {7, mocap, RW},
                                {8, force, W},
                                {11, saved, R},
                                {12, prescribed, W},
                                {15, fixedSteps, R},
                                {16, staticPoses, RW},
                                {22, fixedSizes, R}});
        finishCommands = response ? b.Dispatch("body_controls", "finish_contact_body_commands", bodyCommandCapacity,
                                               {{0, dimensions, R},
                                                {34, bodies, RW},
                                                {2, joints, R},
                                                {3, spans, R},
                                                {5, positions, RW},
                                                {6, velocities, RW},
                                                {8, force, RW},
                                                {10, response->status, R},
                                                {11, saved, R},
                                                {12, prescribed, RW},
                                                {16, staticPoses, W},
                                                {24, pending, W}})
                                  : b.Dispatch("body_controls", "finish_body_commands", bodyCommandCapacity,
                                               {{0, dimensions, R},
                                                {34, bodies, RW},
                                                {2, joints, R},
                                                {3, spans, R},
                                                {8, force, RW},
                                                {11, saved, R},
                                                {24, pending, W}});
        std::vector<Use> stateBindings{
            {0, dimensions, R},  {1, bodies, R},       {2, joints, R},      {5, positions, R}, {6, velocities, R},
            {7, mocap, R},       {9, clocks, R},       {12, prescribed, R}, {13, leaves, R},   {14, states, W, true},
            {15, fixedSteps, R}, {16, staticPoses, R}, {23, activity, R}};
        publishBodies = b.Bind("body_controls", "publish_body_states", nb, stateBindings);
        b.initialize.push_back(publishBodies);
        if (response) {
            stateBindings.push_back({10, response->status, R});
            stateBindings.push_back({26, fixedStatusSlot, RW});
            stateBindings.push_back({27, fixedWindowStarts, R});
            publishBodiesWithStatus = b.Bind("body_controls", "publish_contact_body_states", nb, stateBindings);
        }
    }

    const auto snapshotSlot =
        b.Slot(worldWords(uint64_t{nq} + nv + 1 + uint32_t(response.has_value())), BufferUsageFlags::TransferSource);
    const auto snapshotWidth = std::max({1u, nq, nv});
    auto snapshot = response ? b.Dispatch("state_snapshot", "snapshot_contact_state", snapshotWidth,
                                          {{0, dimensions, R},
                                           {1, positions, R},
                                           {2, velocities, R},
                                           {3, clocks, R},
                                           {4, snapshotSlot, W, true},
                                           {6, response->status, R}})
                             : b.Dispatch("state_snapshot", "snapshot_generalized_state", snapshotWidth,
                                          {{0, dimensions, R},
                                           {1, positions, R},
                                           {2, velocities, R},
                                           {3, clocks, R},
                                           {4, snapshotSlot, W, true}});
    const auto residentSlots = b.slots.size();
    const auto residentPorts = b.ports.size();
    std::vector<ComputeWorkDispatch> handoffPasses;
    std::vector<std::shared_ptr<rhi::ComputeBuffer>> handoffInputs;
    for (const auto &source : handoff.sources) {
        const uint64_t stride = uint64_t{nb} + 1;
        const auto worldCount = source.addresses.size() / stride;
        if (!controlSlots || worldCount == 0 || worldCount > worlds || source.addresses.size() % stride != 0)
            throw std::invalid_argument("inxphygpu topology handoff requires one mapping per controlled body");
        const auto addresses = b.Shared("topologyHandoff", source.addresses);
        // Attach the actual predecessor instead of the matching binding placeholder.
        handoffPasses.push_back(b.Dispatch("body_controls", "import_body_states", nb,
                                           {{0, dimensions, R},
                                            {1, kinematics.bodies, R},
                                            {2, kinematics.joints, R},
                                            {5, positions, RW},
                                            {6, velocities, RW},
                                            {7, kinematics.mocap, RW},
                                            {12, controlSlots->prescribed, RW},
                                            {16, kinematics.staticPoses, RW},
                                            {18, clocks, RW},
                                            {19, controlSlots->fixedSteps, RW},
                                            {20, addresses, R},
                                            {23, controlSlots->activity, RW},
                                            {17, positions, R}}));
        handoffPasses.back().groupCountY = static_cast<uint32_t>(worldCount);
        handoffInputs.push_back(source.states);
        if (source.pendingWrenches) {
            handoffPasses.push_back(b.Dispatch("body_controls", "import_pending_wrenches", nb,
                                               {{0, dimensions, R},
                                                {1, kinematics.bodies, R},
                                                {20, addresses, R},
                                                {24, controlSlots->pendingWrenches, W},
                                                {25, positions, R}}));
            handoffPasses.back().groupCountY = static_cast<uint32_t>(worldCount);
            handoffInputs.push_back(source.pendingWrenches);
        }
    }
    std::vector<const InxPhyGpuStateHandoff::Source *> generalizedImports;
    for (const auto &source : handoff.sources) {
        if (source.generalizedCopies.empty())
            continue;
        const auto copies = b.Shared("generalizedStateHandoff", source.generalizedCopies);
        auto import = b.Dispatch("state_snapshot", "import_generalized_state",
                                 static_cast<uint32_t>(source.generalizedCopies.size()),
                                 {{11, copies, R},
                                  {12, positions, R},
                                  {13, velocities, R},
                                  {14, applied, R},
                                  {15, positions, RW},
                                  {16, velocities, RW},
                                  {17, applied, RW}});
        import.groupCountY = 1;
        LinearGrid(import);
        handoffPasses.push_back(std::move(import));
        generalizedImports.push_back(&source);
    }
    b.initialize.insert(b.initialize.begin() + firstBodyPublication, std::make_move_iterator(handoffPasses.begin()),
                        std::make_move_iterator(handoffPasses.end()));
    std::vector<std::shared_ptr<rhi::ComputeBuffer>> anchorInputs;
    if (response && sceneJointDescriptors != NoModelIndex && model.sceneJoints[0][3] != 0) {
        const auto parameters = sceneJointParameters;
        b.initialize.push_back(
            b.Dispatch("spatial_constraints", "capture_world_joint_anchors", model.sceneJoints[0][0],
                       {{1, sceneJointDescriptors, R}, {16, dimensions, R}, {19, states, R}, {23, parameters, RW}}));
        for (const auto &source : handoff.sources) {
            if (source.worldAnchorCopies.empty())
                continue;
            const auto copies = b.Shared("jointAnchorHandoff", source.worldAnchorCopies);
            auto import = b.Dispatch("spatial_constraints", "import_world_joint_anchors",
                                     static_cast<uint32_t>(source.worldAnchorCopies.size()),
                                     {{23, parameters, RW}, {24, copies, R}, {25, positions, R}});
            import.groupCountY = 1;
            LinearGrid(import);
            b.initialize.push_back(std::move(import));
            anchorInputs.push_back(source.jointParameters);
        }
    }
    const auto firstAnchorImport = b.initialize.size() - anchorInputs.size();
    struct JointImport
    {
        size_t pass;
        std::shared_ptr<rhi::ComputeBuffer> state, reaction;
    };
    std::vector<JointImport> jointImports;
    if (b.sceneJointState != NoModelIndex) {
        for (const auto &source : handoff.sources) {
            if (source.jointStateCopies.empty() || !source.jointState || !source.jointReaction)
                continue;
            const auto copies = b.Shared("sceneJointStateCopies", source.jointStateCopies);
            jointImports.push_back({b.initialize.size(), source.jointState, source.jointReaction});
            auto pass = b.Dispatch("scene_joint_reactions", "import_scene_joint_reactions",
                                   static_cast<uint32_t>(source.jointStateCopies.size()),
                                   {{50, b.sceneJointState, RW},
                                    {54, b.sceneJointReaction, RW},
                                    {7, copies, R},
                                    {8, b.sceneJointState, R},
                                    {9, b.sceneJointReaction, R}});
            pass.groupCountY = 1;
            LinearGrid(pass);
            b.initialize.push_back(std::move(pass));
        }
    }
    if (programs) {
        // The recipe has chosen its actual device variants, but no simulation
        // storage has been instantiated. Keep only programs for background work.
        *programs = b.Programs();
        return {};
    }
    std::vector<rhi::ComputeBufferDesc> initializationStorage;
    for (size_t slot = residentSlots; slot < b.slots.size(); ++slot)
        initializationStorage.push_back(b.slots[slot].allocation);
    b.slots.resize(residentSlots);
    b.ports.resize(residentPorts);
    auto recipe =
        std::make_shared<rhi::ComputeWorkRecipe>(host, std::move(b.slots), std::move(b.ports), std::move(b.dispatches));
    if (!b.reusedPortInputs.empty()) {
        b.reusedPortInputs.erase(
            std::remove_if(b.reusedPortInputs.begin(), b.reusedPortInputs.end(),
                           [residentPorts](const auto &entry) { return entry.first >= residentPorts; }),
            b.reusedPortInputs.end());
    }
    auto work = b.reusedPortInputs.empty() ? recipe->Instantiate() : recipe->InstantiateIndexed(b.reusedPortInputs);
    if (!work)
        return {};

    for (const auto &seed : handoff.worldClocks) {
        if (seed.world >= worlds)
            continue;
        for (auto &upload : b.initial) {
            if (upload.slot == clocks && (seed.world + 1u) * sizeof(float) <= upload.data.size()) {
                std::memcpy(upload.data.data() + seed.world * sizeof(float), &seed.clock, sizeof(float));
            } else if (controlSlots && upload.slot == controlSlots->fixedSteps &&
                       (seed.world + 1u) * sizeof(uint32_t) <= upload.data.size()) {
                std::memcpy(upload.data.data() + seed.world * sizeof(uint32_t), &seed.fixedStep, sizeof(uint32_t));
            }
        }
    }
    std::vector<rhi::ComputeBufferUpdate> initial;
    initial.reserve(b.initial.size());
    const auto &buffers = work->GetBuffers();
    auto initializationBuffers = buffers;
    for (const auto &allocation : initializationStorage) {
        auto buffer = rhi::ComputeBuffer::TryCreatePrivate(host, allocation);
        if (!buffer)
            return {};
        initializationBuffers.push_back(std::move(buffer));
    }
    for (auto &upload : b.initial)
        initial.push_back({initializationBuffers[upload.slot], 0, std::move(upload.data)});
    std::vector<rhi::ComputeDispatchDesc> initialDispatches;
    initialDispatches.reserve(b.initialize.size());
    for (auto &dispatch : b.initialize)
        initialDispatches.push_back(BindDispatch(std::move(dispatch), initializationBuffers));
    for (size_t i = 0; i < handoffInputs.size(); ++i) {
        auto &import = initialDispatches[firstBodyPublication + i];
        import.buffers.back() = handoffInputs[i];
        import.proof->reads.back().byteSize = handoffInputs[i]->GetByteSize();
    }
    for (size_t i = 0; i < generalizedImports.size(); ++i) {
        auto &import = initialDispatches[firstBodyPublication + handoffInputs.size() + i];
        const auto &source = *generalizedImports[i];
        const std::array inputs{source.generalizedPositions, source.generalizedVelocities, source.generalizedForces};
        for (size_t binding = 1; binding <= inputs.size(); ++binding) {
            import.buffers[binding] = inputs[binding - 1];
            import.proof->reads[binding].byteSize = inputs[binding - 1]->GetByteSize();
        }
    }
    for (size_t i = 0; i < anchorInputs.size(); ++i) {
        auto &import = initialDispatches[firstAnchorImport + i];
        import.buffers.back() = anchorInputs[i];
        import.proof->reads.back().byteSize = anchorInputs[i]->GetByteSize();
    }
    for (const auto &source : jointImports) {
        auto &pass = initialDispatches[source.pass];
        pass.buffers[3] = source.state;
        pass.buffers[4] = source.reaction;
        for (auto &read : pass.proof->reads) {
            if (read.binding == 3)
                read.byteSize = source.state->GetByteSize();
            if (read.binding == 4)
                read.byteSize = source.reaction->GetByteSize();
        }
    }
    auto initialize = rhi::PrepareComputeBatch(host, std::move(initial), std::move(initialDispatches));
    InxPhyGpuContactStream contacts;
    if (contactSlots)
        contacts = {buffers[contactSlots->candidateCounts],
                    buffers[contactSlots->counts],
                    buffers[contactSlots->records],
                    response ? buffers[response->status] : nullptr,
                    response ? buffers[response->topology] : nullptr,
                    buffers[contactSlots->narrowphaseStatus]};
    InxPhyGpuRayBuffers rays;
    std::vector<rhi::ComputeDispatchDesc> rayWork;
    InxPhyGpuPublishedRayQuery publishedRays;
    if (particleGeometry) {
        publishedRays.m_particlePoses = buffers[particleGeometry->geometries];
        publishedRays.m_particleShapes = buffers[particleGeometry->shapes];
        publishedRays.m_particleCold = buffers[particleGeometry->data];
    }
    if (raySlots) {
        if (!raySlots->lazyRayBvh) {
            rays = {buffers[raySlots->inputs], publishedRaysEnabled ? nullptr : buffers[raySlots->hits]};
            rayWork.reserve(rayDispatches.size());
            for (auto &dispatch : rayDispatches)
                rayWork.push_back(BindDispatch(std::move(dispatch), buffers));
        }
        if (publishedRaysEnabled) {
            publishedRays.m_settings = buffers[raySlots->settings];
            if (raySlots->lazyRayBvh) {
                auto lazy = std::make_shared<LazyPublishedRayState>();
                lazy->shaderTarget = target;
                lazy->layout = rayLayout;
                lazy->geometryCount = model.dimensions.layout[0];
                lazy->localBounds = buffers[boundCollisionGeometry->bounds];
                lazy->geometryFrames = buffers[boundCollisionGeometry->frames];
                lazy->collisionShapes = buffers[boundCollisionGeometry->shapes];
                lazy->rayMetadata = buffers[raySlots->metadata];
                lazy->convexData = buffers[boundCollisionGeometry->data];
                if (b.HasBuiltRayIndex())
                    lazy->prebuiltIndex = b.TakeBuiltRayIndex();
                else
                    lazy->source = CaptureLazyRayBvhSource(model, *collision, b.ReferenceInitial());
                publishedRays.m_lazyRays = std::move(lazy);
            } else {
                publishedRays.m_inputs = rays.inputs;
                publishedRays.m_inputSettings = buffers[raySlots->inputSettings];
                publishedRays.m_outputSettings = buffers[raySlots->outputSettings];
                publishedRays.m_pack = BindDispatch(std::move(raySlots->pack), buffers);
                publishedRays.m_project = BindDispatch(std::move(raySlots->project), buffers);
                publishedRays.m_traceAll = BindDispatch(std::move(raySlots->traceAll), buffers);
                publishedRays.m_rayWork = std::move(rayWork);
            }
            if (raySlots->closest.kernel) {
                publishedRays.m_closest = BindDispatch(std::move(raySlots->closest), buffers);
                publishedRays.m_closestRequest = buffers[raySlots->closestSettings];
                publishedRays.m_closestResult = buffers[raySlots->closestResult];
                publishedRays.m_overlap = BindDispatch(std::move(raySlots->overlap), buffers);
                publishedRays.m_overlapRequest = buffers[raySlots->overlapRequest];
                publishedRays.m_overlapMask = buffers[raySlots->overlapMask];
            }
            publishedRays.m_geometryCount = model.dimensions.layout[0];
            publishedRays.m_bodyCount = nb;
            publishedRays.m_capacity = rayLayout.raysPerWorld;
            if (publishedGeometry.kernel)
                publishedRays.m_geometry = BindDispatch(std::move(publishedGeometry), buffers);
            if (publishedBodyBounds.select.kernel) {
                auto &bounds = publishedBodyBounds;
                publishedRays.m_selectBounds = BindDispatch(std::move(bounds.select), buffers);
                publishedRays.m_boundsRequest = buffers[bounds.request];
                publishedRays.m_boundsMask = buffers[bounds.mask];
                publishedRays.m_bodyBoundsRows = std::make_shared<const std::vector<uint32_t>>(std::move(bounds.rows));
            }
        }
    }
    if (controlSlots) {
        controls.streams = {buffers[controlSlots->commands], buffers[controlSlots->spans], buffers[controlSlots->saved],
                            bodyCommandCapacity};
        controls.states = buffers[states];
        if (independentScene)
            controls.states->EnableOverwriteStorageReuse();
        controls.activity = buffers[controlSlots->activity];
        controls.pendingWrenches = buffers[controlSlots->pendingWrenches];
        controls.enabledWorlds = buffers[b.worldSelection];
        controls.clocks = buffers[clocks];
        controls.fixedSteps = buffers[controlSlots->fixedSteps];
        controls.bodyCount = nb;
        controls.hasPositions = nq != 0;
        controls.hasVelocities = nv != 0;
        controls.hasKinematicPoses = nm != 0;
        controls.hasStaticPoses = ns != 0;
        controls.hasEditableBodies = true;
        controls.quiescentEligible = true;
        if (planWorlds.kernel)
            controls.planWorlds = BindDispatch(std::move(planWorlds), buffers);
        controls.apply = BindDispatch(std::move(applyCommands), buffers);
        controls.edit = BindDispatch(std::move(editCommands), buffers);
        controls.finish = BindDispatch(std::move(finishCommands), buffers);
        controls.deviceMotion = BindDispatch(std::move(deviceMotion), buffers);
        controls.deviceImpulse = BindDispatch(std::move(deviceImpulse), buffers);
        if (clearResetWarmstart.kernel)
            controls.clearResetWarmstart = BindDispatch(std::move(clearResetWarmstart), buffers);
        controls.publish = BindDispatch(std::move(publishBodies), buffers);
        if (publishBodiesWithStatus.kernel) {
            controls.publishWithStatus = BindDispatch(std::move(publishBodiesWithStatus), buffers);
            controls.fixedStatus = buffers[fixedStatusSlot];
            if (independentScene && controls.fixedStatus)
                controls.fixedStatus->EnableOverwriteStorageReuse();
        }
    }
    ContactReports reports;
    if (response && !response->capture.empty()) {
        reports = {buffers[response->reportRecords],
                   buffers[response->status],
                   buffers[response->reportFilter],
                   buffers[response->inlineReportRecords],
                   {},
                   {},
                   {},
                   worlds * sizeof(uint32_t),
                   worldWords(substeps) * sizeof(uint32_t),
                   response->reportCapacity,
                   response->reportFilterWordsPerWorld,
                   response->reportStationaryWordsPerWorld};
        reports.clear.reserve(response->clearReports.size());
        for (auto &pass : response->clearReports)
            reports.clear.push_back(BindDispatch(std::move(pass), buffers));
        reports.capture.reserve(response->capture.size());
        for (auto &pass : response->capture)
            reports.capture.push_back(BindDispatch(std::move(pass), buffers));
        reports.appendSwept.reserve(response->appendSweptReports.size());
        for (auto &pass : response->appendSweptReports)
            reports.appendSwept.push_back(BindDispatch(std::move(pass), buffers));
    }
    SceneJoints sceneJoints;
    if (b.sceneJointState != NoModelIndex) {
        sceneJoints.state = buffers[b.sceneJointState];
        sceneJoints.reaction = buffers[b.sceneJointReaction];
        sceneJoints.count = b.sceneJointCount;
    }
    if (sceneJointDescriptors != NoModelIndex) {
        sceneJoints.descriptors = buffers[sceneJointDescriptors];
        if (controlSlots)
            sceneJoints.motionKernel = b.Kernel("spatial_constraints", "read_scene_joint_motion", {1, 17, 19, 20, 21});
    }
    if (sceneJointParameters != NoModelIndex) {
        sceneJoints.parameters = buffers[sceneJointParameters];
        sceneJoints.stride = jointParameterStride;
    }
    FixedSubsteps schedule;
    schedule.count = substeps;
    schedule.collisionPasses = collisionPasses;
    if (b.admittedRows != NoModelIndex)
        schedule.admittedRows = buffers[b.admittedRows];
    for (auto &dispatch : begin)
        schedule.begin.push_back(BindDispatch(std::move(dispatch), buffers));
    schedule.continueWindow = schedule.begin;
    if (restoreJointReactions.kernel)
        schedule.restoreJointReactions = BindDispatch(std::move(restoreJointReactions), buffers);
    if (continuingCheckpoint.kernel)
        schedule.continueWindow.back() = BindDispatch(std::move(continuingCheckpoint), buffers);
    if (restore.kernel)
        schedule.restore = BindDispatch(std::move(restore), buffers);
    if (advanceKinematics.kernel)
        schedule.advanceKinematics = BindDispatch(std::move(advanceKinematics), buffers);
    if (restoreKinematics.kernel)
        schedule.restoreKinematics = BindDispatch(std::move(restoreKinematics), buffers);
    if (multiple) {
        if (drive.kernel)
            schedule.drive = BindDispatch(std::move(drive), buffers);
        if (advance.kernel)
            schedule.advance = BindDispatch(std::move(advance), buffers);
        schedule.clock = BindDispatch(std::move(clock), buffers);
    }
    FixedInputs fixedInputs{
        buffers[fixedSizes], buffers[stepSizes], gravitySlot != NoModelIndex ? buffers[gravitySlot] : nullptr,
        response ? buffers[response->settings] : nullptr, response ? response->worldDefaults : ModelWords{}};
    auto step = std::unique_ptr<InxPhyGpuStep>(new InxPhyGpuStep(
        work, BindDispatch(std::move(snapshot), buffers), positions, velocities, applied, std::move(contacts),
        std::move(rays), std::move(rayWork), std::move(controls), std::move(reports), std::move(schedule),
        std::move(sceneJoints), std::move(publishedRays), std::move(fixedInputs)));
    step->m_dimensions = model.dimensions;
    step->m_shaderTarget = target;
    if (collision && collision->sharedConvexData && b.convexModelSlot != NoModelIndex &&
        b.convexModelSlot < buffers.size()) {
        step->m_sharedConvexSource = collision->sharedConvexData;
        step->m_convexModelBuffer = buffers[b.convexModelSlot];
    }
    step->m_singleWorldAvbdColors.reserve(b.singleWorldAvbdColorSlots.size());
    for (const auto slot : b.singleWorldAvbdColorSlots)
        step->m_singleWorldAvbdColors.push_back(buffers[slot]);
    if (!b.scratchPortSlots.empty()) {
        auto scratch = std::make_shared<InxPhyGpuStateHandoff::ScratchPorts>();
        scratch->reserve(b.scratchPortSlots.size());
        for (auto &[name, slot] : b.scratchPortSlots) {
            if (slot < residentSlots && slot < buffers.size() && buffers[slot])
                scratch->emplace_back(std::move(name), buffers[slot]);
        }
        step->m_reusableScratchPorts = std::move(scratch);
    }
    if (response) {
        step->m_constraintRowCapacity = response->constraintRows;
        step->m_contactCapacity = capacity.contactsPerWorld;
        step->m_constraintColumnCapacity = response->constraintColumns;
        step->m_rigidContactColumns = response->rigidContactColumns;
        for (size_t field = 0; field < response->constraintSources.size(); ++field) {
            const auto source = response->constraintSources[field];
            if (source != NoModelIndex)
                step->m_constraintSources[field] = buffers[source];
        }
    }
    return {std::move(step), std::move(initialize)};
}

InxPhyGpuStep::InxPhyGpuStep(std::shared_ptr<rhi::ComputeWorkInstance> work, rhi::ComputeDispatchDesc snapshot,
                             uint32_t positions, uint32_t velocities, uint32_t appliedForces,
                             InxPhyGpuContactStream contacts, InxPhyGpuRayBuffers rays,
                             std::vector<rhi::ComputeDispatchDesc> rayWork, BodyControls controls,
                             ContactReports reports, FixedSubsteps substeps, SceneJoints sceneJoints,
                             InxPhyGpuPublishedRayQuery publishedRays, FixedInputs fixedInputs)
    : m_work(std::move(work)), m_snapshot(std::move(snapshot)), m_positions(positions), m_velocities(velocities),
      m_appliedForces(appliedForces), m_contacts(std::move(contacts)), m_rays(std::move(rays)),
      m_rayWork(std::move(rayWork)), m_controls(std::move(controls)), m_reports(std::move(reports)),
      m_substeps(std::move(substeps)), m_sceneJoints(std::move(sceneJoints)), m_publishedRays(std::move(publishedRays)),
      m_fixedInputs(std::move(fixedInputs))
{
}

} // namespace infernux::physics::inxphygpu
