// SPDX-FileCopyrightText: 2026 Infernux contributors
// SPDX-License-Identifier: Apache-2.0
//
// Runtime compute batch recording, multi-tick fixed substep replay, body command streams, and joint parameter updates.

#include "InxPhyGpuStepBuilder.h"

namespace infernux::physics::inxphygpu
{
using namespace detail;

void InxPhyGpuStep::PrepareSceneFixedPipelines() const
{
    // Warm the fixed programs without materializing the solver's buffer
    // bindings and range proofs for each substep. Fixed blocks capture them
    // when the actual inputs and command streams are known.
    const auto prepare = [](const auto &dispatch) {
        if (dispatch.kernel)
            (void)dispatch.kernel->TryPreparePipeline();
    };
    for (const auto &dispatch : m_substeps.begin)
        prepare(dispatch);
    for (const auto &dispatch : m_substeps.continueWindow)
        prepare(dispatch);
    prepare(m_substeps.advanceKinematics);
    for (const auto &dispatch : m_work->GetRecipe().GetDispatches())
        prepare(dispatch);
    for (const auto &dispatch : m_reports.clear)
        prepare(dispatch);
    for (const auto &dispatch : m_reports.capture)
        prepare(dispatch);
    for (const auto &dispatch : m_reports.appendSwept)
        prepare(dispatch);
    if (m_substeps.count > 1 && (m_substeps.advanceKinematics.kernel || HasContactReports() || m_sceneJoints.state))
        prepare(m_substeps.advance);
    prepare(m_substeps.restoreJointReactions);
    prepare(m_substeps.restore);
    prepare(m_substeps.restoreKinematics);
    prepare(m_substeps.clock);
    prepare(m_controls.publishWithStatus.kernel ? m_controls.publishWithStatus : m_controls.publish);
}

void InxPhyGpuStep::PrepareInitialFixedBlock(bool hasCommands, bool reportContacts) const
{
    auto &cache = BlocksForWorldCount(0);
    if (!hasCommands)
        (void)FixedBlock(cache, reportContacts && m_reports.records ? FixedPart::ContactReports : FixedPart::Initial);
    else if (!m_work->GetRecipe().GetDispatches().empty())
        (void)SolverBlock(cache, SolverPart::Whole);
}

std::shared_ptr<rhi::PreparedComputeBatch> InxPhyGpuStep::Prepare(bool publish,
                                                                  std::vector<rhi::ComputeBufferUpdate> updates) const
{
    std::vector<rhi::ComputeDispatchDesc> dispatches;
    std::vector<rhi::ComputeBufferRead> reads;
    if (publish) {
        dispatches.push_back(m_snapshot);
        const auto &snapshot = m_snapshot.buffers[4]; // Binding 4 is the snapshot output in both entries.
        reads.push_back({snapshot, 0, snapshot->GetByteSize()});
    }
    auto host = m_work->GetRecipe().GetHost();
    return rhi::PrepareComputeBatch(host, std::move(updates), std::move(dispatches), std::move(reads), {},
                                    {{FixedBlock(BlocksForWorldCount(0), FixedPart::Initial)}},
                                    rhi::ComputeBatchSignature::Omit);
}

InxPhyGpuStep::FixedBlocks &InxPhyGpuStep::BlocksForWorldCount(uint32_t worlds) const
{
    auto &full = m_fixedBlocks.front();
    full.worlds = m_controls.worlds;
    if (!m_substeps.admittedRows || worlds == 0 || worlds == full.worlds)
        return full;
    const auto found = std::find_if(m_fixedBlocks.begin() + 1, m_fixedBlocks.end(),
                                    [worlds](const auto &entry) { return entry.worlds == worlds; });
    if (found != m_fixedBlocks.end())
        return *found;
    // Keep the dense block and a bounded set of other frequently used widths.
    auto &entry = m_fixedBlocks[m_nextSparseBlock + 1];
    m_nextSparseBlock = (m_nextSparseBlock + 1) % (m_fixedBlocks.size() - 1);
    entry = FixedBlocks{worlds};
    return entry;
}

void InxPhyGpuStep::AppendNumericalWork(std::vector<rhi::ComputeDispatchDesc> &dispatches, uint32_t worlds) const
{
    const auto first = dispatches.size();
    m_work->AppendDispatches(dispatches);
    LimitAdmittedDispatches(dispatches, first, worlds);
}

void InxPhyGpuStep::LimitAdmittedDispatches(std::vector<rhi::ComputeDispatchDesc> &dispatches, size_t first,
                                            uint32_t worlds) const
{
    if (worlds == m_controls.worlds)
        return;
    const auto &rows = m_substeps.admittedRows;
    for (size_t i = first; i < dispatches.size(); ++i) {
        auto &dispatch = dispatches[i];
        // The admission count sizes these passes. Candidate and solver grids
        // still come from the device buffers produced in their own stages.
        if (std::find(dispatch.buffers.begin(), dispatch.buffers.end(), rows) != dispatch.buffers.end())
            dispatch.groupCountY = worlds;
    }
}

const std::shared_ptr<rhi::ComputeDispatchBlock> &InxPhyGpuStep::FixedBlock(FixedBlocks &cache, FixedPart part) const
{
    auto &block = cache.fixed[static_cast<size_t>(part)];
    if (!block) {
        const bool continuing = part == FixedPart::Continuing || part == FixedPart::ContinuingContactReports;
        const bool reporting = part == FixedPart::ContactReports || part == FixedPart::ContinuingContactReports;
        auto dispatches = continuing ? m_substeps.continueWindow : m_substeps.begin;
        AppendFixedWork(dispatches, 0, reporting, m_controls.streams, cache);
        LimitAdmittedDispatches(dispatches, 0, cache.worlds);
        auto host = m_work->GetRecipe().GetHost();
        block = rhi::PrepareComputeDispatchBlock(host, std::move(dispatches));
    }
    return block;
}

const std::shared_ptr<rhi::ComputeDispatchBlock> &InxPhyGpuStep::SolverBlock(FixedBlocks &cache, SolverPart part) const
{
    auto &block = cache.solver[static_cast<size_t>(part)];
    if (!block) {
        std::vector<rhi::ComputeDispatchDesc> dispatches;
        AppendNumericalWork(dispatches, cache.worlds);
        if (part == SolverPart::Collision)
            dispatches.resize(m_substeps.collisionPasses);
        else if (part == SolverPart::Dynamics)
            dispatches.erase(dispatches.begin(), dispatches.begin() + m_substeps.collisionPasses);
        auto host = m_work->GetRecipe().GetHost();
        block = rhi::PrepareComputeDispatchBlock(host, std::move(dispatches));
    }
    return block;
}

void InxPhyGpuStep::AppendFixedWork(std::vector<rhi::ComputeDispatchDesc> &dispatches, uint32_t spans,
                                    bool captureContacts, const BodyCommandStreams &streams, FixedBlocks &cache,
                                    std::vector<SubstepStages> stages,
                                    std::vector<rhi::ComputeDispatchBlockUse> *blocks) const
{
    using Stage = PhysicsParticipantStage;
    auto drive = m_substeps.drive;
    const bool driving = spans != 0 && drive.kernel;
    const bool kinematics = static_cast<bool>(m_substeps.advanceKinematics.kernel);
    if (driving) {
        BindBodyCommandStreams(drive, streams, 0, spans);
        drive.groupCountX = (spans - 1) / 64 + 1;
        LinearGrid(drive);
    }
    const bool reporting = captureContacts && m_reports.records;
    const auto numericalDispatches = m_work->GetRecipe().GetDispatches().size();
    const bool sweptReporting = reporting && !m_reports.appendSwept.empty();
    const bool advancing = driving || kinematics || reporting || bool(m_sceneJoints.state);
    const auto width =
        (blocks ? 0 : numericalDispatches) + driving + kinematics + 2 * reporting + sweptReporting + advancing;
    auto stepWidth = dispatches.size() + m_substeps.count * width + 4;
    for (const auto &substep : stages)
        for (const auto &phase : substep)
            stepWidth += phase.size();
    dispatches.reserve(stepWidth);
    const auto append = [&](uint32_t substep, Stage stage) {
        auto &phase = stages[substep][static_cast<size_t>(stage)];
        dispatches.insert(dispatches.end(), std::make_move_iterator(phase.begin()),
                          std::make_move_iterator(phase.end()));
    };
    const auto replay = [&](SolverPart part) {
        blocks->push_back({SolverBlock(cache, part), 1, static_cast<uint32_t>(dispatches.size())});
    };
    const auto middle = m_substeps.collisionPasses;
    for (uint32_t substep = 0; substep < m_substeps.count; ++substep) {
        if (driving)
            dispatches.push_back(drive);
        if (kinematics)
            dispatches.push_back(m_substeps.advanceKinematics);
        if (!stages.empty())
            append(substep, Stage::Predict);
        if (!blocks) {
            AppendNumericalWork(dispatches, cache.worlds);
        } else if (!stages.empty() && (!stages[substep][static_cast<size_t>(Stage::Prepare)].empty() ||
                                       !stages[substep][static_cast<size_t>(Stage::Exchange)].empty())) {
            if (middle != 0)
                replay(SolverPart::Collision);
            append(substep, Stage::Prepare);
            append(substep, Stage::Exchange);
            if (middle != numericalDispatches)
                replay(SolverPart::Dynamics);
        } else if (numericalDispatches != 0) {
            replay(SolverPart::Whole);
        }
        if (reporting) {
            dispatches.push_back(m_reports.clear[substep]);
            dispatches.push_back(m_reports.capture[substep]);
        }
        if (sweptReporting)
            dispatches.push_back(m_reports.appendSwept[substep]);
        if (!stages.empty())
            append(substep, Stage::Accept);
        if (advancing && substep + 1 < m_substeps.count)
            dispatches.push_back(m_substeps.advance);
    }
    if (m_substeps.restoreJointReactions.kernel)
        dispatches.push_back(m_substeps.restoreJointReactions);
    if (m_substeps.restore.kernel)
        dispatches.push_back(m_substeps.restore);
    if (m_substeps.restoreKinematics.kernel)
        dispatches.push_back(m_substeps.restoreKinematics);
    if (m_substeps.clock.kernel)
        dispatches.push_back(m_substeps.clock);
}

namespace
{
void AppendDeviceBodyExchange(
    rhi::ComputeHost &host, uint32_t worldCount, const std::vector<uint8_t> &motionTypes,
    const rhi::ComputeDispatchDesc &deviceMotionTemplate, const rhi::ComputeDispatchDesc &deviceImpulseTemplate,
    const InxPhyGpuDeviceBodyExchange &batch, bool integrate, std::set<std::pair<uint32_t, uint32_t>> *savedBodies,
    std::vector<InxPhyGpuBodyCommand> *commands, std::vector<rhi::ComputeBufferUpdate> &uploads,
    std::vector<rhi::ComputeDispatchDesc> &phase, std::vector<rhi::ComputeDispatchDesc> &&stageDispatches)
{
    const auto portEnd = [&host](const PhysicsDeviceBufferRange &port, uint64_t minWords) {
        const auto bytes = minWords * sizeof(float);
        const auto end = port.buffer ? std::min(port.byteEnd, port.buffer->GetByteSize()) : 0u;
        if (!port.buffer || !host.SharesServicesWith(port.buffer->GetHost()) ||
            port.buffer->GetDesc().scalarType != rhi::ComputeScalarType::Float32 || port.buffer->GetDesc().lanes != 1 ||
            port.byteOffset % sizeof(float) != 0 || port.byteOffset > end || bytes > end - port.byteOffset ||
            end / sizeof(float) > UINT32_MAX)
            throw std::invalid_argument("inxphygpu rigid exchange requires a scalar f32 port on the physics device");
        return end;
    };
    if (batch.world >= worldCount || batch.bodies.empty())
        throw std::invalid_argument("inxphygpu rigid exchange requires enrolled bodies");
    if (!batch.impulseFloatOffsets.empty() && batch.impulseFloatOffsets.size() != batch.bodies.size())
        throw std::invalid_argument("inxphygpu rigid exchange impulse offsets must match body count");
    const auto &input = batch.impulses;
    const auto &motion = batch.motion;
    const auto inputEnd =
        portEnd(input, batch.impulseFloatOffsets.empty() ? batch.bodies.size() * uint64_t{6} : uint64_t{6});
    const auto bytes = inputEnd - input.byteOffset;
    const auto motionBytes =
        motion.buffer ? (portEnd(motion, batch.bodies.size() * uint64_t{16}) - motion.byteOffset) : 0;
    const uint32_t minFloatOffset = static_cast<uint32_t>(input.byteOffset / sizeof(float));
    const uint32_t endFloatOffset = static_cast<uint32_t>(inputEnd / sizeof(float));
    uint32_t first = minFloatOffset;
    uint32_t firstMotion = static_cast<uint32_t>(motion.byteOffset / sizeof(float));
    std::set<uint32_t> addressed;
    std::vector<ModelWords> rows;
    rows.reserve(batch.bodies.size());
    for (size_t idx = 0; idx < batch.bodies.size(); ++idx) {
        const auto body = batch.bodies[idx];
        if (body >= motionTypes.size() || motionTypes[body] != DynamicControl || !addressed.insert(body).second)
            throw std::invalid_argument("inxphygpu rigid exchange requires distinct dynamic bodies");
        const uint32_t impOff = batch.impulseFloatOffsets.empty() ? first : batch.impulseFloatOffsets[idx];
        if (impOff < minFloatOffset || impOff + 6u > endFloatOffset)
            throw std::invalid_argument("inxphygpu rigid exchange impulse offset exceeds port bounds");
        rows.push_back({batch.world, body, impOff, firstMotion});
        first += 6;
        firstMotion += 16;
        if (integrate && savedBodies && commands && savedBodies->emplace(batch.world, body).second)
            commands->push_back({batch.world, body, InxPhyGpuBodyCommandKind::ApplyPendingWrench});
    }
    using Usage = rhi::BufferUsageFlags;
    auto indices = std::make_shared<rhi::ComputeBuffer>(
        host, rhi::ComputeBufferDesc{rows.size() * 4, rhi::ComputeScalarType::UInt32, 1,
                                     Usage::Storage | Usage::TransferDestination});
    rhi::ComputeBufferUpdate upload{indices, 0, std::vector<uint8_t>(indices->GetByteSize())};
    std::memcpy(upload.data.data(), rows.data(), upload.data.size());
    uploads.push_back(std::move(upload));
    const auto groups = (static_cast<uint32_t>(rows.size()) - 1) / 64 + 1;
    if (motionBytes != 0) {
        auto gather = deviceMotionTemplate;
        gather.buffers[6] = indices;
        gather.buffers[7] = motion.buffer;
        gather.proof->reads[6] = {6, 0, indices->GetByteSize()};
        gather.proof->writes.push_back({7, motion.byteOffset, motionBytes});
        gather.groupCountX = groups;
        LinearGrid(gather);
        phase.push_back(std::move(gather));
    }
    phase.insert(phase.end(), std::make_move_iterator(stageDispatches.begin()),
                 std::make_move_iterator(stageDispatches.end()));
    auto dispatch = deviceImpulseTemplate;
    dispatch.buffers[6] = std::move(indices);
    dispatch.buffers[7] = input.buffer;
    dispatch.proof->reads[6] = {6, 0, dispatch.buffers[6]->GetByteSize()};
    dispatch.proof->reads[7] = {7, input.byteOffset, bytes};
    dispatch.groupCountX = groups;
    LinearGrid(dispatch);
    phase.push_back(std::move(dispatch));
}
} // namespace

std::vector<InxPhyGpuStep::SubstepStages>
InxPhyGpuStep::PrepareFixedStages(std::vector<InxPhyGpuFixedStageWork> stages,
                                  std::vector<InxPhyGpuBodyCommand> &commands,
                                  std::vector<rhi::ComputeBufferUpdate> &uploads) const
{
    if (stages.empty())
        return {};

    std::set<std::pair<uint32_t, uint32_t>> savedBodies;
    for (const auto &command : commands)
        savedBodies.emplace(command.world, command.body);
    auto host = m_work->GetRecipe().GetHost();
    std::vector<SubstepStages> work(m_substeps.count);
    for (auto &stage : stages) {
        auto &phase = work.at(stage.substep).at(static_cast<size_t>(stage.stage));
        uploads.insert(uploads.end(), std::make_move_iterator(stage.updates.begin()),
                       std::make_move_iterator(stage.updates.end()));
        if (!stage.bodies) {
            phase.insert(phase.end(), std::make_move_iterator(stage.dispatches.begin()),
                         std::make_move_iterator(stage.dispatches.end()));
            continue;
        }
        AppendDeviceBodyExchange(host, m_controls.worlds, m_controls.motion, m_controls.deviceMotion,
                                 m_controls.deviceImpulse, *stage.bodies, true, &savedBodies, &commands, uploads, phase,
                                 std::move(stage.dispatches));
    }
    return work;
}

std::shared_ptr<InxPhyGpuConstraintTape> InxPhyGpuStep::RecordConstraints(std::vector<SubstepStages> &stages) const
{
    if (m_constraintRowCapacity == 0)
        return {};
    auto host = m_work->GetRecipe().GetHost();
    StepBuilder builder(host, m_shaderTarget, 1);
    const auto copy = builder.Kernel("constraint_adjoint", "capture_constraint_buffer", {16, 17});
    const auto expandColumns = m_rigidContactColumns ? builder.Kernel("constraint_transpose",
                                                                      "capture_rigid_contact_columns", {0, 2, 3, 4, 25})
                                                     : nullptr;
    const auto clear = builder.Kernel("constraint_transpose", "clear_tape_transpose", {0, 23, 24});
    const auto count = builder.Kernel("constraint_transpose", "count_tape_transpose", {0, 2, 3, 4, 23});
    const auto prefix = builder.Kernel("constraint_transpose", "prefix_tape_transpose", {0, 23});
    const auto scatter = builder.Kernel("constraint_transpose", "scatter_tape_transpose", {0, 2, 3, 4, 23, 24});
    const auto sort = builder.Kernel("constraint_transpose", "sort_tape_transpose", {0, 23, 24});
    auto tape = std::make_shared<InxPhyGpuConstraintTape>();
    tape->worlds = m_controls.worlds;
    tape->dofs = m_dimensions.state[1];
    tape->rowCapacity = m_constraintRowCapacity;
    tape->columnCapacity = m_constraintColumnCapacity;
    tape->substeps.resize(m_substeps.count);
    stages.resize(m_substeps.count);
    const auto allocate = [&host](uint64_t words) {
        return std::make_shared<rhi::ComputeBuffer>(
            host, rhi::ComputeBufferDesc{words, rhi::ComputeScalarType::UInt32, 1,
                                         rhi::BufferUsageFlags::Storage | rhi::BufferUsageFlags::TransferSource});
    };
    const auto groups = [](uint64_t elements) { return static_cast<uint32_t>((elements - 1) / 64 + 1); };
    const uint64_t rowItems = uint64_t{tape->worlds} * tape->rowCapacity;
    const uint64_t columnItems = uint64_t{tape->worlds} * tape->columnCapacity;
    const uint64_t dofItems = uint64_t{tape->worlds} * tape->dofs;
    const uint64_t addressWords = 2 * dofItems + tape->worlds;
    for (size_t substep = 0; substep < tape->substeps.size(); ++substep) {
        auto &accept = stages[substep][static_cast<size_t>(PhysicsParticipantStage::Accept)];
        auto &outputs = tape->substeps[substep];
        using Binding = std::pair<std::shared_ptr<rhi::ComputeBuffer>, rhi::ComputeBufferAccess>;
        const auto dispatch = [&accept](const std::shared_ptr<rhi::ComputeKernel> &kernel, uint32_t groups,
                                        std::initializer_list<Binding> bindings) {
            rhi::ComputeDispatchDesc desc;
            desc.kernel = kernel;
            desc.groupCountX = groups;
            LinearGrid(desc);
            desc.proof.emplace();
            uint32_t index = 0;
            for (const auto &[buffer, access] : bindings) {
                desc.buffers.push_back(buffer);
                desc.bufferAccesses.push_back(access);
                const rhi::ComputeBindingRange range{index++, 0, buffer->GetByteSize()};
                if (access != W)
                    desc.proof->reads.push_back(range);
                if (access != R)
                    desc.proof->writes.push_back(range);
            }
            accept.push_back(std::move(desc));
        };
        for (size_t field = 0; field < m_constraintSources.size(); ++field) {
            const auto &source = m_constraintSources[field];
            if (!source)
                continue;
            if (field == static_cast<size_t>(ConstraintTapeBuffer::MassTopology)) {
                // Mass topology is immutable for the lifetime of this numerical layout.
                outputs[field] = source;
                continue;
            }
            if (expandColumns && field == static_cast<size_t>(ConstraintTapeBuffer::Columns))
                continue;
            const auto words = source->GetByteSize() / sizeof(uint32_t);
            outputs[field] = allocate(words);
            dispatch(copy, groups(words), {{source, R}, {outputs[field], W}});
        }
        const auto get = [&outputs](ConstraintTapeBuffer field) -> auto & {
            return outputs[static_cast<size_t>(field)];
        };
        const auto &settings = get(ConstraintTapeBuffer::Settings);
        const auto &counts = get(ConstraintTapeBuffer::Counts);
        const auto &rows = get(ConstraintTapeBuffer::Rows);
        if (expandColumns) {
            auto &decoded = get(ConstraintTapeBuffer::Columns) = allocate(2 * columnItems);
            const auto &packed = m_constraintSources[static_cast<size_t>(ConstraintTapeBuffer::Columns)];
            dispatch(expandColumns, groups(rowItems),
                     {{settings, R}, {counts, R}, {rows, R}, {packed, R}, {decoded, W}});
        }
        const auto &columns = get(ConstraintTapeBuffer::Columns);
        const auto &offsets = get(ConstraintTapeBuffer::TransposeOffsets) = allocate(addressWords);
        const auto &entries = get(ConstraintTapeBuffer::TransposeEntries) = allocate(2 * columnItems);
        dispatch(clear, groups(std::max(addressWords, columnItems)), {{settings, R}, {offsets, W}, {entries, W}});
        dispatch(count, groups(rowItems), {{settings, R}, {counts, R}, {rows, R}, {columns, R}, {offsets, RW}});
        dispatch(prefix, tape->worlds, {{settings, R}, {offsets, RW}});
        dispatch(scatter, groups(rowItems),
                 {{settings, R}, {counts, R}, {rows, R}, {columns, R}, {offsets, RW}, {entries, RW}});
        dispatch(sort, groups(dofItems), {{settings, R}, {offsets, R}, {entries, RW}});
    }
    return tape;
}

std::shared_ptr<rhi::PreparedComputeBatch> InxPhyGpuStep::PrepareControlled(
    std::vector<InxPhyGpuBodyCommand> commands, InxPhyGpuBodyPublication publication,
    std::vector<rhi::ComputeBufferUpdate> updates, bool captureContacts,
    std::vector<InxPhyGpuJointParameterUpdate> jointUpdates, const std::vector<InxPhyGpuFixedInputUpdate> &fixedInputs,
    std::vector<InxPhyGpuFixedStageWork> projectStages, std::vector<rhi::ComputeDispatchDesc> outputDispatches,
    uint32_t fixedTicks, std::vector<rhi::ComputeBufferRead> outputReads, const std::vector<uint32_t> &enabledWorlds,
    uint32_t activeWorlds, bool statusPackedWithOutput, std::shared_ptr<InxPhyGpuConstraintTape> *constraintTape) const
{
    if (!m_controls.states)
        throw std::logic_error("inxphygpu step has no rigid body control layout");
    std::vector<rhi::ComputeDispatchDesc> dispatches;
    if (!enabledWorlds.empty()) {
        const auto bytes = enabledWorlds.size() * sizeof(uint32_t);
        auto &data =
            updates.emplace_back(rhi::ComputeBufferUpdate{m_controls.enabledWorlds, 0, std::vector<uint8_t>(bytes)})
                .data;
        std::memcpy(data.data(), enabledWorlds.data(), bytes);
        if (m_controls.planWorlds.kernel)
            dispatches.push_back(m_controls.planWorlds);
    }
    m_fixedInputs.Append(updates, fixedInputs, m_substeps.count);
    AppendJointEdits(updates, std::move(jointUpdates));
    auto stageWork = PrepareFixedStages(std::move(projectStages), commands, updates);
    if (constraintTape) {
        if (fixedTicks != 1)
            throw std::logic_error("inxphygpu constraint recording requires one admitted fixed tick");
        *constraintTape = RecordConstraints(stageWork);
    }
    if (publication == InxPhyGpuBodyPublication::None && !outputDispatches.empty())
        throw std::invalid_argument("inxphygpu fixed outputs require the final body-state writer");
    const bool replayFixed = commands.empty() && stageWork.empty();
    const bool reportContacts = captureContacts && m_reports.records;
    if (fixedTicks == 0)
        throw std::logic_error("inxphygpu controlled step requires at least one fixed tick");
    const bool reportOnFirstTick = reportContacts && fixedTicks == 1;
    auto &cache = BlocksForWorldCount(activeWorlds);
    if (replayFixed && !reportContacts && fixedTicks == 1 && publication == InxPhyGpuBodyPublication::None &&
        dispatches.empty() && cache.worlds == m_controls.worlds)
        return Prepare(false, std::move(updates));
    std::vector<rhi::ComputeDispatchBlockUse> blocks;
    if (replayFixed) {
        // Contact capture uses resident storage. Snapshot destinations attach afterwards and can rotate independently.
        const auto part = reportOnFirstTick ? FixedPart::ContactReports : FixedPart::Initial;
        blocks.push_back({FixedBlock(cache, part), 1, static_cast<uint32_t>(dispatches.size())});
    } else {
        const auto firstFixed = dispatches.size();
        dispatches.insert(dispatches.end(), m_substeps.begin.begin(), m_substeps.begin.end());
        const auto &streams = BodyCommandStorage(commands.size());
        const auto spanCount = AppendBodyCommands(std::move(commands), true, streams, updates, dispatches);
        AppendFixedWork(dispatches, spanCount, reportOnFirstTick, streams, cache, std::move(stageWork), &blocks);
        if (spanCount != 0) {
            auto finish = m_controls.finish;
            BindBodyCommandStreams(finish, streams, 0, spanCount);
            finish.groupCountX = (spanCount - 1) / 64 + 1;
            LinearGrid(finish);
            dispatches.push_back(std::move(finish));
        }
        LimitAdmittedDispatches(dispatches, firstFixed, cache.worlds);
    }
    if (fixedTicks > 1) {
        if (reportContacts) {
            if (fixedTicks > 2)
                blocks.push_back({FixedBlock(cache, FixedPart::Continuing), fixedTicks - 2,
                                  static_cast<uint32_t>(dispatches.size())});
            blocks.push_back(
                {FixedBlock(cache, FixedPart::ContinuingContactReports), 1, static_cast<uint32_t>(dispatches.size())});
        } else {
            blocks.push_back(
                {FixedBlock(cache, FixedPart::Continuing), fixedTicks - 1, static_cast<uint32_t>(dispatches.size())});
        }
    }
    if (publication != InxPhyGpuBodyPublication::None)
        AppendBodyPublication(dispatches, true);
    dispatches.insert(dispatches.end(), std::make_move_iterator(outputDispatches.begin()),
                      std::make_move_iterator(outputDispatches.end()));
    if (publication == InxPhyGpuBodyPublication::Cpu)
        outputReads.push_back({m_controls.states, 0, m_controls.states->GetByteSize()});
    if (publication == InxPhyGpuBodyPublication::Status && FixedStatus() && !statusPackedWithOutput)
        outputReads.push_back({m_controls.fixedStatus, 0, m_controls.fixedStatus->GetByteSize()});
    if (reportContacts) {
        // With one world and substep the authoritative slice starts at zero.
        // Multiple slices share the compact stream and its additional raw count.
        const bool singleSlice = m_reports.countsBytes == sizeof(uint32_t);
        const uint64_t stationaryBytes =
            uint64_t{m_controls.worlds} * m_reports.stationaryWordsPerWorld * sizeof(uint32_t);
        const auto countBytes =
            m_reports.countsBytes + (singleSlice && stationaryBytes == 0 ? 0 : sizeof(uint32_t)) + stationaryBytes;
        outputReads.push_back({m_reports.counts, m_reports.countsOffset, countBytes});
        const auto &source = singleSlice ? m_reports.records : m_reports.inlineRecords;
        const auto available = std::min(m_reports.records->GetByteSize(), source->GetByteSize());
        outputReads.push_back({source, 0, m_contactReadbackPrefix.ByteSize(available, sizeof(InxPhyGpuContactReport))});
    }
    auto host = m_work->GetRecipe().GetHost();
    return rhi::PrepareComputeBatch(host, std::move(updates), std::move(dispatches), std::move(outputReads), {}, blocks,
                                    rhi::ComputeBatchSignature::Omit);
}

std::shared_ptr<rhi::PreparedComputeBatch> InxPhyGpuStep::PrepareFixedStatusDetails() const
{
    auto host = m_work->GetRecipe().GetHost();
    return rhi::PrepareComputeBatch(host, {}, {}, {WorldHeaders()});
}

rhi::ComputeBufferRead InxPhyGpuStep::WorldHeaders() const
{
    const auto bytes = sizeof(ModelWords) * uint64_t{m_controls.worlds};
    return {m_controls.states, m_controls.states->GetByteSize() - bytes, bytes};
}

std::shared_ptr<rhi::PreparedComputeBatch> InxPhyGpuStep::PrepareEdits(
    std::vector<InxPhyGpuBodyCommand> commands, std::vector<InxPhyGpuJointParameterUpdate> jointUpdates,
    std::vector<rhi::ComputeBufferUpdate> updates, std::vector<InxPhyGpuFixedStageWork> deviceStages) const
{
    if (!m_controls.states)
        throw std::logic_error("inxphygpu step has no rigid body control layout");
    AppendJointEdits(updates, std::move(jointUpdates));
    std::vector<rhi::ComputeDispatchDesc> dispatches;
    const bool hasCommands = !commands.empty();
    if (hasCommands) {
        const auto &streams = BodyCommandStorage(commands.size());
        AppendBodyCommands(std::move(commands), false, streams, updates, dispatches);
    }
    bool hasDeviceImpulses = false;
    auto host = m_work->GetRecipe().GetHost();
    for (auto &stage : deviceStages) {
        updates.insert(updates.end(), std::make_move_iterator(stage.updates.begin()),
                       std::make_move_iterator(stage.updates.end()));
        if (!stage.bodies) {
            dispatches.insert(dispatches.end(), std::make_move_iterator(stage.dispatches.begin()),
                              std::make_move_iterator(stage.dispatches.end()));
            continue;
        }
        hasDeviceImpulses = true;
        AppendDeviceBodyExchange(host, m_controls.worlds, m_controls.motion, m_controls.deviceMotion,
                                 m_controls.deviceImpulse, *stage.bodies, false, nullptr, nullptr, updates, dispatches,
                                 std::move(stage.dispatches));
    }
    if (hasCommands || hasDeviceImpulses)
        AppendBodyPublication(dispatches, false);
    return rhi::PrepareComputeBatch(host, std::move(updates), std::move(dispatches));
}

void InxPhyGpuStep::AppendWorldClockSync(std::vector<rhi::ComputeBufferUpdate> &updates,
                                         const std::vector<InxPhyGpuStateHandoff::WorldClockSeed> &clocks) const
{
    if (clocks.empty() || !m_controls.clocks || !m_controls.fixedSteps || !m_controls.states)
        return;
    const uint64_t headerBase =
        5ull * uint64_t{m_controls.worlds} * uint64_t{m_controls.bodyCount} * sizeof(ModelWords);
    for (const auto &entry : clocks) {
        if (entry.world >= m_controls.worlds)
            continue;
        auto &clockBytes =
            updates
                .emplace_back(rhi::ComputeBufferUpdate{m_controls.clocks, uint64_t{entry.world} * sizeof(float),
                                                       std::vector<uint8_t>(sizeof(float))})
                .data;
        std::memcpy(clockBytes.data(), &entry.clock, sizeof(float));
        auto &stepBytes =
            updates
                .emplace_back(rhi::ComputeBufferUpdate{m_controls.fixedSteps, uint64_t{entry.world} * sizeof(uint32_t),
                                                       std::vector<uint8_t>(sizeof(uint32_t))})
                .data;
        std::memcpy(stepBytes.data(), &entry.fixedStep, sizeof(uint32_t));
        const ModelWords header{FloatWord(entry.clock), 0u, entry.fixedStep, 1u};
        auto &headerBytes = updates
                                .emplace_back(rhi::ComputeBufferUpdate{
                                    m_controls.states, headerBase + uint64_t{entry.world} * sizeof(ModelWords),
                                    std::vector<uint8_t>(sizeof(ModelWords))})
                                .data;
        std::memcpy(headerBytes.data(), &header, sizeof(ModelWords));
    }
}

void InxPhyGpuStep::AppendJointEdits(std::vector<rhi::ComputeBufferUpdate> &updates,
                                     std::vector<InxPhyGpuJointParameterUpdate> jointUpdates) const
{
    std::vector<uint64_t> wakeRows;
    for (const auto &update : jointUpdates) {
        for (const auto body : update.dynamicEndpoints) {
            if (body != NoModelIndex)
                wakeRows.push_back(uint64_t{update.world} * m_controls.motion.size() + body);
        }
    }
    std::sort(wakeRows.begin(), wakeRows.end());
    wakeRows.erase(std::unique(wakeRows.begin(), wakeRows.end()), wakeRows.end());
    m_sceneJoints.Append(updates, std::move(jointUpdates));
    for (const auto row : wakeRows) {
        const uint32_t jointEdited = 1;
        auto &bytes = updates
                          .emplace_back(rhi::ComputeBufferUpdate{m_controls.activity,
                                                                 row * sizeof(ModelWords) + 3 * sizeof(uint32_t),
                                                                 std::vector<uint8_t>(sizeof(jointEdited))})
                          .data;
        std::memcpy(bytes.data(), &jointEdited, sizeof(jointEdited));
    }
}

const InxPhyGpuStep::BodyCommandStreams &InxPhyGpuStep::BodyCommandStorage(size_t count) const
{
    const auto &initial = m_controls.streams;
    const auto &current = m_expandedBodyCommands.capacity ? m_expandedBodyCommands : initial;
    if (count <= current.capacity)
        return current;
    if (count > MaxBodyCommands)
        throw std::length_error("inxphygpu body commands exceed the shader address space");
    const auto capacity = static_cast<uint32_t>(
        std::max(uint64_t{count}, std::min(uint64_t{MaxBodyCommands}, uint64_t{2} * current.capacity)));
    auto host = m_work->GetRecipe().GetHost();
    const auto allocate = [&](const auto &prototype, uint64_t words) {
        auto desc = prototype->GetDesc();
        desc.elementCount = words;
        auto buffer = rhi::ComputeBuffer::TryCreatePrivate(host, desc);
        if (!buffer)
            throw std::runtime_error("inxphygpu command stream could not reserve device storage");
        return buffer;
    };
    m_expandedBodyCommands = {
        allocate(initial.commands, uint64_t{capacity} * sizeof(InxPhyGpuBodyCommand) / sizeof(uint32_t)),
        allocate(initial.spans, (uint64_t{capacity} + 1) * 4),
        allocate(initial.saved, uint64_t{capacity} * SavedMotionWords), capacity};
    return m_expandedBodyCommands;
}

void InxPhyGpuStep::BindBodyCommandStreams(rhi::ComputeDispatchDesc &dispatch, const BodyCommandStreams &streams,
                                           uint32_t commands, uint32_t spans) const
{
    const auto &initial = m_controls.streams;
    const auto bind = [&](const auto &prototype, const auto &storage, uint64_t bytes, bool written = false) {
        const auto found = std::find(dispatch.buffers.begin(), dispatch.buffers.end(), prototype);
        if (found == dispatch.buffers.end())
            return;
        const auto binding = static_cast<uint32_t>(found - dispatch.buffers.begin());
        *found = storage;
        for (auto &range : dispatch.proof->reads)
            if (range.binding == binding)
                range.byteSize = bytes;
        if (written && dispatch.bufferAccesses[binding] == W)
            dispatch.proof->writes.push_back({binding, 0, bytes});
    };
    bind(initial.commands, streams.commands, uint64_t{commands} * sizeof(InxPhyGpuBodyCommand));
    bind(initial.spans, streams.spans, (uint64_t{spans} + 1) * sizeof(ModelWords));
    bind(initial.saved, streams.saved, uint64_t{spans} * SavedMotionWords * sizeof(uint32_t), true);
}

uint32_t InxPhyGpuStep::AppendBodyCommands(std::vector<InxPhyGpuBodyCommand> commands, bool integrate,
                                           const BodyCommandStreams &streams,
                                           std::vector<rhi::ComputeBufferUpdate> &updates,
                                           std::vector<rhi::ComputeDispatchDesc> &dispatches) const
{
    if (commands.empty())
        return 0;
    const auto key = [](const auto &command) { return std::tie(command.world, command.body); };
    std::stable_sort(commands.begin(), commands.end(), [&](const auto &a, const auto &b) { return key(a) < key(b); });
    std::vector<ModelWords> spans(1);
    bool hasReset = false;
    for (uint32_t index = 0; index < commands.size(); ++index) {
        const auto &command = commands[index];
        const auto kind = command.kind;
        const auto motion = m_controls.motion.at(command.body);
        hasReset |= kind == InxPhyGpuBodyCommandKind::ResetMotion && motion == DynamicControl;
        const bool move =
            kind == InxPhyGpuBodyCommandKind::MovePosition || kind == InxPhyGpuBodyCommandKind::MoveRotation;
        const bool dynamic =
            (kind >= InxPhyGpuBodyCommandKind::Force && kind <= InxPhyGpuBodyCommandKind::ForceAtPosition) ||
            kind == InxPhyGpuBodyCommandKind::ApplyPendingWrench || kind == InxPhyGpuBodyCommandKind::SetGravityFactor;
        const auto drive =
            move && command.poseFlags == InxPhyGpuPoseCommandFlags::TemporaryStatic ? StaticControl : KinematicControl;
        if (command.world >= m_controls.worlds || motion == Uncontrolled || motion == ArticulatedControl ||
            (move && motion != drive) || (dynamic && motion != DynamicControl) ||
            (motion == StaticControl && !move && kind > InxPhyGpuBodyCommandKind::SetRotation))
            throw std::invalid_argument("inxphygpu body command does not match its world or motion type");
        if (!integrate && (move || kind == InxPhyGpuBodyCommandKind::ApplyPendingWrench))
            throw std::invalid_argument("Kinematic targets and wrench consumption require a fixed step");
        if (move && (!std::isfinite(command.point[0]) || command.point[0] <= 0.0f || !std::isfinite(command.point[1]) ||
                     command.point[1] < 0.0f))
            throw std::invalid_argument("Physics movement requires a positive duration and nonnegative speed limit");
        if (index == 0 || key(command) != key(commands[index - 1]))
            spans.push_back({command.world, command.body, index, 0});
        ++spans.back()[3];
    }

    const auto spanCount = static_cast<uint32_t>(spans.size() - 1);
    spans[0] = {spanCount, 0, m_substeps.count, 0};
    auto &spansUpload = updates.emplace_back(
        rhi::ComputeBufferUpdate{streams.spans, 0, std::vector<uint8_t>(spans.size() * sizeof(ModelWords))});
    std::memcpy(spansUpload.data.data(), spans.data(), spansUpload.data.size());
    auto &commandsUpload = updates.emplace_back(rhi::ComputeBufferUpdate{
        streams.commands, 0, std::vector<uint8_t>(commands.size() * sizeof(InxPhyGpuBodyCommand))});
    std::memcpy(commandsUpload.data.data(), commands.data(), commandsUpload.data.size());

    const auto append = [&](rhi::ComputeDispatchDesc dispatch) {
        BindBodyCommandStreams(dispatch, streams, static_cast<uint32_t>(commands.size()), spanCount);
        dispatch.groupCountX = (spanCount - 1) / 64 + 1;
        LinearGrid(dispatch);
        dispatches.push_back(std::move(dispatch));
    };
    if (hasReset)
        append(m_controls.clearResetWarmstart);
    append(integrate ? m_controls.apply : m_controls.edit);
    return spanCount;
}

void InxPhyGpuStep::AppendBodyPublication(std::vector<rhi::ComputeDispatchDesc> &dispatches, bool includeStatus) const
{
    dispatches.push_back(includeStatus && m_controls.publishWithStatus.kernel ? m_controls.publishWithStatus
                                                                              : m_controls.publish);
}

void InxPhyGpuStep::SceneJoints::Append(std::vector<rhi::ComputeBufferUpdate> &updates,
                                        std::vector<InxPhyGpuJointParameterUpdate> values) const
{
    const auto key = [](const auto &value) { return std::tie(value.world, value.offset); };
    // Keep the last edit for each field while combining adjacent transfer ranges.
    std::stable_sort(values.begin(), values.end(), [&](const auto &a, const auto &b) { return key(a) < key(b); });
    rhi::ComputeBufferUpdate *range = nullptr;
    constexpr auto recordBytes = sizeof(ModelWords);
    for (size_t index = 0; index < values.size(); ++index) {
        const auto &value = values[index];
        if (index + 1 < values.size() && key(value) == key(values[index + 1]))
            continue;
        const auto record = uint64_t{value.world} * stride + value.offset;
        std::visit(
            [&](const auto &data) {
                if (value.offset >= stride || sizeof(data) > (uint64_t{stride} - value.offset) * recordBytes ||
                    !parameters || record >= parameters->GetByteSize() / recordBytes)
                    throw std::invalid_argument("inxphygpu joint update does not match its enrolled world or record");
                const auto offset = record * recordBytes;
                if (!range || offset > range->offset + range->data.size())
                    range = &updates.emplace_back(rhi::ComputeBufferUpdate{parameters, offset, {}});
                const auto local = static_cast<size_t>(offset - range->offset);
                range->data.resize(local + sizeof(data));
                std::memcpy(range->data.data() + local, &data, sizeof(data));
            },
            value.value);
    }
}

void InxPhyGpuStep::FixedInputs::Append(std::vector<rhi::ComputeBufferUpdate> &updates,
                                        const std::vector<InxPhyGpuFixedInputUpdate> &values, uint32_t substeps) const
{
    const float divisions = static_cast<float>(substeps);
    for (const auto &entry : values) {
        const auto &input = entry.value;
        if (!std::isfinite(input.duration) || input.duration / divisions <= 0.0f || !std::isfinite(input.gravity.x) ||
            !std::isfinite(input.gravity.y) || !std::isfinite(input.gravity.z))
            throw std::invalid_argument("inxphygpu fixed inputs require a positive duration and finite gravity");
    }

    // Consecutive changed rows share one transfer. Each family retains the
    // other rows in its resident buffer and does not change shader bindings.
    const auto upload = [&](const auto &buffer, uint64_t base, auto changed, const auto &pack) {
        rhi::ComputeBufferUpdate *range = nullptr;
        for (const auto &entry : values) {
            if (!(entry.*changed))
                continue;
            const auto row = pack(entry.value);
            const auto offset = base + uint64_t{entry.world} * sizeof(row);
            if (!range || range->offset + range->data.size() != offset)
                range = &updates.emplace_back(rhi::ComputeBufferUpdate{buffer, offset, {}});
            const auto end = range->data.size();
            range->data.resize(end + sizeof(row));
            std::memcpy(range->data.data() + end, &row, sizeof(row));
        }
    };
    const auto duration = &InxPhyGpuFixedInputUpdate::durationChanged;
    upload(timestep, 0, duration, [](const auto &input) { return input.duration; });
    if (substep != timestep)
        upload(substep, 0, duration, [&](const auto &input) { return input.duration / divisions; });
    if (gravity)
        upload(gravity, 0, &InxPhyGpuFixedInputUpdate::gravityChanged,
               [](const auto &input) { return ModelVector{input.gravity.x, input.gravity.y, input.gravity.z, 0.0f}; });
    if (constraints)
        upload(constraints, 2 * sizeof(ModelWords), duration, [&](const auto &input) {
            auto row = constraintDefaults;
            row[0] = FloatWord(input.duration / divisions);
            return row;
        });
}

void InxPhyGpuStep::AppendContactReportFilter(std::vector<rhi::ComputeBufferUpdate> &updates, uint32_t world,
                                              const std::vector<uint32_t> &words) const
{
    if (!m_reports.filter || world >= m_controls.worlds || words.size() != m_reports.filterWordsPerWorld)
        return;
    const uint64_t bytes = uint64_t{m_reports.filterWordsPerWorld} * sizeof(uint32_t);
    auto &upload = updates.emplace_back(
        rhi::ComputeBufferUpdate{m_reports.filter, uint64_t{world} * bytes, std::vector<uint8_t>(bytes)});
    std::memcpy(upload.data.data(), words.data(), bytes);
}

std::shared_ptr<rhi::PreparedComputeBatch>
InxPhyGpuStep::ReadSingleSliceContactReports(uint32_t count, rhi::ComputeReadback &prefix,
                                             std::vector<InxPhyGpuContactReport> &reports) const
{
    constexpr auto recordBytes = sizeof(InxPhyGpuContactReport);
    const auto received =
        m_contactReadbackPrefix.AcceptSingleSlice(count, m_reports.capacity, prefix.GetByteSize(), recordBytes);
    reports.reserve(count);
    reports.resize(received);
    const uint64_t prefixBytes = uint64_t{received} * recordBytes;
    prefix.ReadPrefixInto(reports.data(), prefixBytes);
    if (received == count)
        return {};
    // Keep the accepted prefix in the pending publication and append just the missing records.
    const uint64_t tailBytes = uint64_t{count - received} * recordBytes;
    auto host = m_work->GetRecipe().GetHost();
    return rhi::PrepareComputeBatch(host, {}, {}, {{m_reports.records, prefixBytes, tailBytes}});
}

std::shared_ptr<rhi::PreparedComputeBatch> InxPhyGpuStep::PrepareContactReports(const std::vector<uint32_t> &counts,
                                                                                uint32_t inlineCount) const
{
    // Learn the raw compact count, including rejected worlds whose earlier
    // substeps can still occupy that shared prefix. Only accepted rows are read.
    m_contactReadbackPrefix.Observe(inlineCount, InlineContactReportCapacity);
    constexpr auto recordBytes = sizeof(InxPhyGpuContactReport);
    std::vector<rhi::BufferCopyRegion> ranges;
    uint64_t total = 0;
    for (size_t slice = 0; slice < counts.size(); ++slice) {
        const auto count = counts[slice];
        if (count > m_reports.capacity)
            throw std::logic_error("Accepted inxphygpu contact report count exceeds its world capacity");
        if (count == 0)
            continue;
        const uint64_t base = uint64_t{slice} * m_reports.capacity * recordBytes;
        const uint64_t bytes = uint64_t{count} * recordBytes;
        if (!ranges.empty() && ranges.back().sourceOffset + ranges.back().byteSize == base) {
            ranges.back().byteSize += bytes;
        } else {
            ranges.push_back({base, total, bytes});
        }
        total += bytes;
    }
    if (ranges.empty())
        return {};
    auto host = m_work->GetRecipe().GetHost();
    if (ranges.size() == 1)
        return rhi::PrepareComputeBatch(host, {}, {}, {{m_reports.records, ranges.front().sourceOffset, total}});
    if (!m_packedContactReports || m_packedContactReports->GetByteSize() < total) {
        using Usage = rhi::BufferUsageFlags;
        m_packedContactReports =
            rhi::ComputeBuffer::TryCreatePrivate(host, {total / sizeof(uint32_t), rhi::ComputeScalarType::UInt32, 1,
                                                        Usage::TransferDestination | Usage::TransferSource});
        if (!m_packedContactReports)
            throw std::runtime_error("inxphygpu could not reserve the packed contact report");
    }
    std::vector<rhi::ComputeBufferCopy> copies;
    copies.reserve(ranges.size());
    for (const auto &range : ranges)
        copies.push_back({m_reports.records, m_packedContactReports, range});
    return rhi::PrepareComputeBatch(host, {}, {}, {{m_packedContactReports, 0, total}}, std::move(copies));
}

std::shared_ptr<rhi::ComputeBuffer> InxPhyGpuStep::BodyStates() const noexcept
{
    return m_controls.states;
}

PhysicsGpuJointMotionRead InxPhyGpuStep::PrepareJointMotion(const PhysicsGpuPoseSource &source,
                                                            const std::vector<uint32_t> &rows, bool readback) const
{
    if (rows.empty())
        return {};
    constexpr auto bodyBytes = sizeof(InxPhyGpuBodyState);
    if (!m_sceneJoints.motionKernel)
        throw std::invalid_argument("inxphygpu joint motion requires its native scene body publication");
    const auto count = static_cast<uint32_t>(rows.size());
    const auto resultBytes = uint64_t{count} * sizeof(PhysicsGpuJointMotion);
    auto host = m_work->GetRecipe().GetHost();
    using Usage = rhi::BufferUsageFlags;
    auto request = std::make_shared<rhi::ComputeBuffer>(
        host, rhi::ComputeBufferDesc{uint64_t{count} + 3, rhi::ComputeScalarType::UInt32, 1,
                                     Usage::Storage | Usage::TransferDestination});
    auto motion = std::make_shared<rhi::ComputeBuffer>(
        host, rhi::ComputeBufferDesc{resultBytes / sizeof(float), rhi::ComputeScalarType::Float32, 1,
                                     Usage::Storage | Usage::TransferSource});
    const uint32_t header[]{count, static_cast<uint32_t>(source.firstRow),
                            static_cast<uint32_t>(source.firstRow / source.bodyCount)};
    rhi::ComputeBufferUpdate upload{request, 0, std::vector<uint8_t>(request->GetByteSize())};
    std::memcpy(upload.data.data(), header, sizeof(header));
    std::memcpy(upload.data.data() + sizeof(header), rows.data(), uint64_t{count} * sizeof(uint32_t));
    rhi::ComputeDispatchDesc dispatch;
    dispatch.kernel = m_sceneJoints.motionKernel;
    dispatch.buffers = {m_sceneJoints.descriptors, m_sceneJoints.parameters, source.states, request, motion};
    dispatch.bufferAccesses = {R, R, R, R, W};
    dispatch.groupCountX = (count - 1) / 64 + 1;
    LinearGrid(dispatch);
    dispatch.proof = rhi::ComputeDispatchProof{{{0, 0, m_sceneJoints.descriptors->GetByteSize()},
                                                {1, 0, m_sceneJoints.parameters->GetByteSize()},
                                                {2, source.firstRow * bodyBytes, source.bodyCount * bodyBytes},
                                                {3, 0, request->GetByteSize()}},
                                               {{4, 0, resultBytes}},
                                               {}};
    std::vector<rhi::ComputeBufferRead> reads;
    if (readback)
        reads.push_back({motion, 0, resultBytes});
    auto packet = rhi::PrepareComputeBatch(host, {std::move(upload)}, {std::move(dispatch)}, std::move(reads));
    return {std::move(packet), std::move(motion), count};
}

void InxPhyGpuStep::AppendFixedJointMotion(const PhysicsGpuPoseSource &source, const std::vector<uint32_t> &rows,
                                           std::shared_ptr<rhi::ComputeBuffer> &requestCache,
                                           std::shared_ptr<rhi::ComputeBuffer> &outputCache,
                                           std::vector<rhi::ComputeBufferUpdate> &updates,
                                           std::vector<rhi::ComputeDispatchDesc> &dispatches,
                                           std::vector<rhi::ComputeBufferRead> &reads) const
{
    if (rows.empty() || !m_sceneJoints.motionKernel)
        return;
    constexpr auto bodyBytes = sizeof(InxPhyGpuBodyState);
    const auto count = static_cast<uint32_t>(rows.size());
    const auto requestWords = uint64_t{count} + 3;
    const auto requestBytes = requestWords * sizeof(uint32_t);
    const auto resultBytes = uint64_t{count} * sizeof(PhysicsGpuJointMotion);
    auto host = m_work->GetRecipe().GetHost();
    using Usage = rhi::BufferUsageFlags;
    if (!requestCache || requestCache->GetByteSize() != requestBytes ||
        !requestCache->HasInitializedRange(0, requestBytes)) {
        requestCache = std::make_shared<rhi::ComputeBuffer>(
            host, rhi::ComputeBufferDesc{requestWords, rhi::ComputeScalarType::UInt32, 1,
                                         Usage::Storage | Usage::TransferDestination});
        const uint32_t header[]{count, static_cast<uint32_t>(source.firstRow),
                                static_cast<uint32_t>(source.firstRow / source.bodyCount)};
        rhi::ComputeBufferUpdate upload{requestCache, 0, std::vector<uint8_t>(requestBytes)};
        std::memcpy(upload.data.data(), header, sizeof(header));
        std::memcpy(upload.data.data() + sizeof(header), rows.data(), uint64_t{count} * sizeof(uint32_t));
        updates.push_back(std::move(upload));
    }
    if (!outputCache || outputCache->GetByteSize() < resultBytes) {
        outputCache = std::make_shared<rhi::ComputeBuffer>(
            host, rhi::ComputeBufferDesc{resultBytes / sizeof(float), rhi::ComputeScalarType::Float32, 1,
                                         Usage::Storage | Usage::TransferSource});
    }
    rhi::ComputeDispatchDesc dispatch;
    dispatch.kernel = m_sceneJoints.motionKernel;
    dispatch.buffers = {m_sceneJoints.descriptors, m_sceneJoints.parameters, source.states, requestCache, outputCache};
    dispatch.bufferAccesses = {R, R, R, R, W};
    dispatch.groupCountX = (count - 1) / 64 + 1;
    LinearGrid(dispatch);
    dispatch.proof = rhi::ComputeDispatchProof{{{0, 0, m_sceneJoints.descriptors->GetByteSize()},
                                                {1, 0, m_sceneJoints.parameters->GetByteSize()},
                                                {2, source.firstRow * bodyBytes, source.bodyCount * bodyBytes},
                                                {3, 0, requestBytes}},
                                               {{4, 0, resultBytes}},
                                               {}};
    dispatches.push_back(std::move(dispatch));
    reads.push_back({outputCache, 0, resultBytes});
}

const std::shared_ptr<rhi::ComputeBuffer> &InxPhyGpuStep::Positions() const noexcept
{
    return m_work->GetBuffers()[m_positions];
}

const std::shared_ptr<rhi::ComputeBuffer> &InxPhyGpuStep::Velocities() const noexcept
{
    return m_work->GetBuffers()[m_velocities];
}

const std::shared_ptr<rhi::ComputeBuffer> &InxPhyGpuStep::AppliedForces() const noexcept
{
    return m_work->GetBuffers()[m_appliedForces];
}

// Snapshot only state that survives a fixed boundary. Every range is one world
// slice, including the separately packed publication header. Contact generation,
// island graphs, constraint rows and AVBD scratch are reconstructed by fixed work.
std::vector<rhi::ComputeBufferRead> InxPhyGpuStep::SnapshotRanges(uint32_t world, bool capacityHandoff,
                                                                  const InxPhyGpuStep *sourceLayout) const
{
    if (world >= m_controls.worlds || !m_controls.states)
        throw std::invalid_argument("GPU snapshot requires an enrolled controlled world");
    std::vector<rhi::ComputeBufferRead> ranges;
    const auto &buffers = m_work->GetBuffers();
    for (const auto &port : m_work->GetRecipe().GetPorts()) {
        const auto &name = port.name;
        if (name == "avbdContactHistory") {
            // The sorted row map indexes raw contact records. Capacity growth relocates
            // these sections independently. Material-anchor scratch and the geometry
            // lookup cache are rebuilt by the solver and absent from snapshots.
            const auto &source = sourceLayout ? *sourceLayout : *this;
            if (source.m_constraintRowCapacity > m_constraintRowCapacity ||
                source.m_contactCapacity > m_contactCapacity)
                throw std::invalid_argument("AVBD state transfer requires sufficient contact and row capacity");
            const uint64_t stride = port.range.byteSize / m_controls.worlds;
            const uint64_t worldOffset = port.range.offset + world * stride;
            const auto append = [&](uint64_t word, uint64_t size) {
                if (size)
                    ranges.push_back(
                        {buffers[port.range.slot], worldOffset + word * sizeof(uint32_t), size * sizeof(uint32_t)});
            };
            append(0, 1ull + source.m_constraintRowCapacity);
            append(1ull + m_constraintRowCapacity, uint64_t{AvbdHistoryRecordWords} * source.m_contactCapacity);
            const uint64_t jointOffset = 1ull + m_constraintRowCapacity +
                                         uint64_t{AvbdHistoryRecordWords + AvbdHistoryAnchorWords} * m_contactCapacity;
            append(jointOffset, stride / sizeof(uint32_t) - jointOffset - 2ull * m_dimensions.layout[0]);
            continue;
        }
        const bool persistent = name == "qpos" || name == "qvel" || name == "time" || name == "timestep" ||
                                name == "fixedTimestep" || name == "gravity" || name == "appliedForce" ||
                                name == "kinematicPoses" || name == "staticPoses" || name == "prescribedMotion" ||
                                name == "acceptedFixedSteps" || name == "bodyActivity" || name == "pendingWrenches" ||
                                name == "previousAcceleration" || name == "sceneSleepSpheres" ||
                                name == "sceneJointParameters" || name == "sceneJointState" ||
                                name == "sceneJointReaction" || (name == "bodies" && m_controls.hasEditableBodies);
        if (!persistent)
            continue;
        // The predecessor publication transfers the clock. Rebuild seeds the
        // admitted gravity and durations, including dt / substeps. A single
        // step aliases the two duration ports, a refined retry splits them.
        if (capacityHandoff && (name == "time" || name == "acceptedFixedSteps" || name == "timestep" ||
                                name == "fixedTimestep" || name == "gravity"))
            continue;
        // Empty generalized arrays and absent pose tables have a shared, unused
        // placeholder allocation. They carry no state for any world.
        if ((name == "qpos" && !m_controls.hasPositions) ||
            ((name == "qvel" || name == "appliedForce" || name == "previousAcceleration") &&
             !m_controls.hasVelocities) ||
            (name == "kinematicPoses" && !m_controls.hasKinematicPoses) ||
            (name == "staticPoses" && !m_controls.hasStaticPoses))
            continue;
        auto bytes = port.range.byteSize;
        if (name == "acceptedFixedSteps")
            bytes = uint64_t{m_controls.worlds} * sizeof(uint32_t); // final word is substep scratch
        if (bytes % m_controls.worlds != 0)
            throw std::logic_error("GPU snapshot persistent state has an invalid world stride");
        const auto stride = bytes / m_controls.worlds;
        ranges.push_back({buffers[port.range.slot], port.range.offset + world * stride, stride});
    }
    const auto stride = uint64_t{m_controls.bodyCount} * sizeof(InxPhyGpuBodyState);
    ranges.push_back({m_controls.states, world * stride, stride});
    if (!capacityHandoff)
        ranges.push_back(
            {m_controls.states, m_controls.worlds * stride + world * sizeof(ModelWords), sizeof(ModelWords)});
    return ranges;
}

std::vector<std::vector<uint8_t>> InxPhyGpuStep::CaptureWorldState(uint32_t world) const
{
    auto host = m_work->GetRecipe().GetHost();
    return rhi::CaptureComputeRanges(host, SnapshotRanges(world));
}

void InxPhyGpuStep::ValidateWorldState(uint32_t world, const std::vector<std::vector<uint8_t>> &state) const
{
    const auto ranges = SnapshotRanges(world);
    if (state.size() != ranges.size())
        throw std::invalid_argument("GPU snapshot solver layout has changed");
    for (size_t i = 0; i < ranges.size(); ++i)
        if (state[i].size() != ranges[i].byteSize)
            throw std::invalid_argument("GPU snapshot solver state size has changed");
}

const InxPhyGpuStep::VramSnapshotTemplate &
InxPhyGpuStep::EnsureVramSnapshotTemplate(uint64_t snapshotId, const std::vector<std::vector<uint8_t>> &state,
                                          std::vector<rhi::ComputeBufferUpdate> &uploads) const
{
    if (snapshotId != 0) {
        const auto found = m_vramSnapshots.find(snapshotId);
        if (found != m_vramSnapshots.end())
            return found->second;
    }
    uint64_t totalBytes = 0;
    std::vector<uint64_t> offsets;
    offsets.reserve(state.size());
    for (const auto &slice : state) {
        offsets.push_back(totalBytes);
        totalBytes += (slice.size() + 3u) & ~uint64_t{3u};
    }
    totalBytes = std::max<uint64_t>(4u, totalBytes);
    auto host = m_work->GetRecipe().GetHost();
    using Usage = rhi::BufferUsageFlags;
    auto buffer = std::make_shared<rhi::ComputeBuffer>(
        host, rhi::ComputeBufferDesc{totalBytes / sizeof(uint32_t), rhi::ComputeScalarType::UInt32, 1,
                                     Usage::Storage | Usage::TransferSource | Usage::TransferDestination});
    rhi::ComputeBufferUpdate upload{buffer, 0, std::vector<uint8_t>(totalBytes, 0)};
    for (size_t i = 0; i < state.size(); ++i) {
        if (!state[i].empty())
            std::memcpy(upload.data.data() + offsets[i], state[i].data(), state[i].size());
    }
    uploads.push_back(std::move(upload));

    const uint64_t key = snapshotId != 0 ? snapshotId : (++m_ephemeralSnapshotSeed | (uint64_t{1} << 63));
    if (m_vramSnapshots.size() >= 64 && !m_vramSnapshotOrder.empty()) {
        m_vramSnapshots.erase(m_vramSnapshotOrder.front());
        m_vramSnapshotOrder.pop_front();
    }
    m_vramSnapshotOrder.push_back(key);
    auto [it, _] = m_vramSnapshots.emplace(key, VramSnapshotTemplate{std::move(buffer), std::move(offsets)});
    return it->second;
}

rhi::SubmissionTicket InxPhyGpuStep::RestoreWorldState(uint32_t world, const std::vector<std::vector<uint8_t>> &state,
                                                       uint64_t snapshotId) const
{
    return RestoreWorldsBatch({SnapshotBatchEntry{world, 0, snapshotId, &state}});
}

rhi::SubmissionTicket InxPhyGpuStep::RestoreWorldsBatch(const std::vector<SnapshotBatchEntry> &entries) const
{
    if (entries.empty())
        return {};
    for (const auto &entry : entries) {
        if (!entry.state)
            throw std::invalid_argument("GPU snapshot batch entry has null state");
        ValidateWorldState(entry.world, *entry.state);
    }
    std::vector<rhi::ComputeBufferUpdate> uploads;
    std::vector<rhi::ComputeBufferCopy> copies;
    for (const auto &entry : entries) {
        const auto &tmpl = EnsureVramSnapshotTemplate(entry.snapshotId, *entry.state, uploads);
        const auto ranges = SnapshotRanges(entry.world);
        copies.reserve(copies.size() + ranges.size());
        for (size_t i = 0; i < ranges.size(); ++i) {
            if (ranges[i].byteSize == 0)
                continue;
            copies.push_back(
                {tmpl.buffer, ranges[i].buffer, {tmpl.sliceOffsets[i], ranges[i].offset, ranges[i].byteSize}});
        }
    }
    auto host = m_work->GetRecipe().GetHost();
    auto batch = rhi::PrepareComputeBatch(host, std::move(uploads), {}, {}, std::move(copies), {},
                                          rhi::ComputeBatchSignature::Omit);
    const auto ticket = batch->Submit();
    batch->GetCompletion().Wait();
    return ticket;
}

std::shared_ptr<rhi::ComputeKernel> InxPhyGpuStep::GetMaskedRestoreKernel() const
{
    if (!m_maskedRestoreKernel) {
        auto host = m_work->GetRecipe().GetHost();
        StepBuilder builder(host, m_shaderTarget, 1);
        m_maskedRestoreKernel = builder.Kernel("state_snapshot", "restore_masked_world_slice", {7, 8, 9, 10});
    }
    return m_maskedRestoreKernel;
}

rhi::SubmissionTicket InxPhyGpuStep::RestoreWorldsDeviceMask(const std::shared_ptr<rhi::ComputeBuffer> &maskBuffer,
                                                             uint64_t maskByteOffset, uint32_t maskMode,
                                                             const std::vector<SnapshotBatchEntry> &entries,
                                                             std::vector<rhi::ComputeBufferUpdate> uploads) const
{
    if (entries.empty())
        return {};
    auto host = m_work->GetRecipe().GetHost();
    if (!maskBuffer || !host.SharesServicesWith(maskBuffer->GetHost()))
        throw std::invalid_argument("GPU masked world restore requires a mask buffer on the physics device");
    for (const auto &entry : entries) {
        if (!entry.state)
            throw std::invalid_argument("GPU snapshot batch entry has null state");
        ValidateWorldState(entry.world, *entry.state);
    }
    if (maskByteOffset > UINT32_MAX)
        throw std::invalid_argument("GPU masked restore mask offset exceeds its shader address range");
    for (const auto &entry : entries)
        if (entry.additionalRanges)
            for (const auto &range : *entry.additionalRanges) {
                if (!range.buffer || !host.SharesServicesWith(range.buffer->GetHost()) ||
                    range.offset > range.buffer->GetByteSize() ||
                    range.data.size() > range.buffer->GetByteSize() - range.offset || range.offset % sizeof(uint32_t) ||
                    range.data.size() % sizeof(uint32_t) || range.buffer->GetByteSize() / sizeof(uint32_t) > UINT32_MAX)
                    throw std::invalid_argument("GPU masked participant restore requires valid aligned device ranges");
            }
    (void)GetMaskedRestoreKernel();

    // Build a single combined template buffer if entries use multiple distinct snapshots,
    // or reuse the cached single-snapshot VRAM template when all entries share one snapshot.
    const uint64_t firstSnapId = entries.front().snapshotId;
    const bool sharedSnapshot =
        firstSnapId != 0 && std::all_of(entries.begin(), entries.end(),
                                        [firstSnapId](const auto &e) { return e.snapshotId == firstSnapId; });
    std::shared_ptr<rhi::ComputeBuffer> templateBuf;
    std::vector<std::vector<uint64_t>> entrySliceWordOffsets(entries.size());
    if (sharedSnapshot) {
        const auto &tmpl = EnsureVramSnapshotTemplate(firstSnapId, *entries.front().state, uploads);
        templateBuf = tmpl.buffer;
        for (size_t e = 0; e < entries.size(); ++e) {
            entrySliceWordOffsets[e].resize(tmpl.sliceOffsets.size());
            for (size_t s = 0; s < tmpl.sliceOffsets.size(); ++s)
                entrySliceWordOffsets[e][s] = tmpl.sliceOffsets[s] / sizeof(uint32_t);
        }
    } else {
        uint64_t totalWords = 0;
        for (size_t e = 0; e < entries.size(); ++e) {
            const auto &st = *entries[e].state;
            entrySliceWordOffsets[e].reserve(st.size());
            for (const auto &slice : st) {
                entrySliceWordOffsets[e].push_back(totalWords);
                totalWords += (slice.size() + 3u) / sizeof(uint32_t);
            }
        }
        totalWords = std::max<uint64_t>(1u, totalWords);
        using Usage = rhi::BufferUsageFlags;
        templateBuf = std::make_shared<rhi::ComputeBuffer>(
            host, rhi::ComputeBufferDesc{totalWords, rhi::ComputeScalarType::UInt32, 1,
                                         Usage::Storage | Usage::TransferDestination});
        rhi::ComputeBufferUpdate upload{templateBuf, 0, std::vector<uint8_t>(totalWords * sizeof(uint32_t), 0)};
        for (size_t e = 0; e < entries.size(); ++e) {
            const auto &st = *entries[e].state;
            for (size_t s = 0; s < st.size(); ++s)
                if (!st[s].empty())
                    std::memcpy(upload.data.data() + entrySliceWordOffsets[e][s] * sizeof(uint32_t), st[s].data(),
                                st[s].size());
        }
        uploads.push_back(std::move(upload));
    }

    struct AdditionalSlice
    {
        uint32_t maskIndex;
        rhi::ComputeBufferRead target;
        std::shared_ptr<rhi::ComputeBuffer> source;
        uint32_t sourceWordOffset;
    };
    std::vector<AdditionalSlice> additional;
    constexpr uint64_t maximumSliceBytes = 8u * 1024u * 1024u;
    using Usage = rhi::BufferUsageFlags;
    for (const auto &entry : entries)
        if (entry.additionalRanges)
            for (const auto &range : *entry.additionalRanges) {
                if (range.data.empty())
                    continue;
                auto source = std::make_shared<rhi::ComputeBuffer>(
                    host, rhi::ComputeBufferDesc{range.data.size() / sizeof(uint32_t), rhi::ComputeScalarType::UInt32,
                                                 1, Usage::Storage | Usage::TransferDestination});
                for (uint64_t offset = 0; offset < range.data.size();) {
                    const auto bytes = std::min<uint64_t>(maximumSliceBytes, range.data.size() - offset);
                    const auto first = range.data.data() + offset;
                    uploads.push_back({source, offset, {first, first + bytes}});
                    additional.push_back({entry.maskIndex,
                                          {range.buffer, range.offset + offset, bytes},
                                          source,
                                          static_cast<uint32_t>(offset / sizeof(uint32_t))});
                    offset += bytes;
                }
            }
    const auto sampleRanges = SnapshotRanges(entries.front().world);
    const size_t sliceCount = sampleRanges.size();
    std::vector<std::vector<rhi::ComputeBufferRead>> allRanges;
    allRanges.reserve(entries.size());
    for (const auto &entry : entries)
        allRanges.push_back(SnapshotRanges(entry.world));

    const uint64_t sliceMetaBytes = 4u * (1u + entries.size()) * sizeof(uint32_t);
    const uint64_t metaAlignment =
        std::max<uint64_t>(sizeof(uint32_t), host.device.GetCapabilities().limits.minStorageBufferOffsetAlignment);
    const uint64_t metaStride = ((sliceMetaBytes + metaAlignment - 1u) / metaAlignment) * metaAlignment;
    auto metaBuf = std::make_shared<rhi::ComputeBuffer>(
        host, rhi::ComputeBufferDesc{(sliceCount + additional.size()) * metaStride / sizeof(uint32_t),
                                     rhi::ComputeScalarType::UInt32, 1, Usage::Storage | Usage::TransferDestination});
    rhi::ComputeBufferUpdate metaUpload{metaBuf, 0, std::vector<uint8_t>(metaBuf->GetByteSize(), 0)};

    std::vector<rhi::ComputeDispatchDesc> dispatches;
    dispatches.reserve(sliceCount + additional.size());
    for (size_t s = 0; s < sliceCount; ++s) {
        const auto &dstBuf = sampleRanges[s].buffer;
        // A physics-only reset keeps the world's currently authored fixed inputs.
        if (dstBuf == m_fixedInputs.timestep || dstBuf == m_fixedInputs.substep || dstBuf == m_fixedInputs.gravity)
            continue;
        const uint64_t sliceBytes = sampleRanges[s].byteSize;
        if (sliceBytes == 0 || sliceBytes % sizeof(uint32_t) != 0)
            continue;
        const uint32_t wordsPerWorld = static_cast<uint32_t>(sliceBytes / sizeof(uint32_t));
        const uint64_t sliceMetaByteOffset = s * metaStride;
        const uint32_t header[4]{wordsPerWorld, static_cast<uint32_t>(entries.size()),
                                 static_cast<uint32_t>(maskByteOffset), maskMode};
        std::memcpy(metaUpload.data.data() + sliceMetaByteOffset, header, sizeof(header));
        for (size_t e = 0; e < entries.size(); ++e) {
            const uint32_t row[4]{entries[e].maskIndex, static_cast<uint32_t>(entrySliceWordOffsets[e][s]),
                                  static_cast<uint32_t>(allRanges[e][s].offset / sizeof(uint32_t)), 0u};
            std::memcpy(metaUpload.data.data() + sliceMetaByteOffset + (1u + e) * sizeof(row), row, sizeof(row));
        }

        rhi::ComputeDispatchDesc dispatch;
        dispatch.kernel = m_maskedRestoreKernel;
        dispatch.buffers = {metaBuf, maskBuffer, templateBuf, dstBuf};
        dispatch.bufferAccesses = {R, R, R, RW};
        dispatch.bufferSlices = {{sliceMetaByteOffset, sliceMetaBytes},
                                 {0, maskBuffer->GetByteSize()},
                                 {0, templateBuf->GetByteSize()},
                                 {0, dstBuf->GetByteSize()}};
        dispatch.groupCountX = (wordsPerWorld + 63u) / 64u;
        dispatch.groupCountY = static_cast<uint32_t>(entries.size());
        dispatch.groupCountZ = (dispatch.groupCountX - 1u) / 65535u + 1u;
        dispatch.groupCountX = std::min(dispatch.groupCountX, 65535u);
        dispatch.proof = rhi::ComputeDispatchProof{{{0, sliceMetaByteOffset, sliceMetaBytes},
                                                    {1, 0, maskBuffer->GetByteSize()},
                                                    {2, 0, templateBuf->GetByteSize()},
                                                    {3, 0, dstBuf->GetByteSize()}},
                                                   {},
                                                   {}};
        dispatches.push_back(std::move(dispatch));
    }
    for (size_t i = 0; i < additional.size(); ++i) {
        const auto &slice = additional[i];
        const uint64_t metaOffset = (sliceCount + i) * metaStride;
        constexpr uint64_t bytes = 8 * sizeof(uint32_t);
        const uint32_t header[4]{static_cast<uint32_t>(slice.target.byteSize / sizeof(uint32_t)), 1,
                                 static_cast<uint32_t>(maskByteOffset), maskMode};
        const uint32_t row[4]{slice.maskIndex, slice.sourceWordOffset,
                              static_cast<uint32_t>(slice.target.offset / sizeof(uint32_t)), 0};
        std::memcpy(metaUpload.data.data() + metaOffset, header, sizeof(header));
        std::memcpy(metaUpload.data.data() + metaOffset + sizeof(header), row, sizeof(row));
        rhi::ComputeDispatchDesc dispatch;
        dispatch.kernel = m_maskedRestoreKernel;
        dispatch.buffers = {metaBuf, maskBuffer, slice.source, slice.target.buffer};
        dispatch.bufferAccesses = {R, R, R, RW};
        dispatch.bufferSlices = {{metaOffset, bytes},
                                 {0, maskBuffer->GetByteSize()},
                                 {0, slice.source->GetByteSize()},
                                 {0, slice.target.buffer->GetByteSize()}};
        dispatch.groupCountX = (header[0] + 63u) / 64u;
        dispatch.proof = rhi::ComputeDispatchProof{{{0, metaOffset, bytes},
                                                    {1, 0, maskBuffer->GetByteSize()},
                                                    {2, 0, slice.source->GetByteSize()},
                                                    {3, slice.target.offset, slice.target.byteSize}},
                                                   {},
                                                   {}};
        dispatches.push_back(std::move(dispatch));
    }
    uploads.push_back(std::move(metaUpload));
    auto batch = rhi::PrepareComputeBatch(host, std::move(uploads), std::move(dispatches), {}, {}, {},
                                          rhi::ComputeBatchSignature::Omit);
    return batch->Submit();
}

} // namespace infernux::physics::inxphygpu
