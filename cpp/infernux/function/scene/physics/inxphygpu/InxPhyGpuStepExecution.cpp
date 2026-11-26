// SPDX-FileCopyrightText: 2026 Infernux contributors
// SPDX-License-Identifier: Apache-2.0
//
// Runtime compute batch recording, multi-tick fixed substep replay, body command streams, and joint parameter updates.

#include "InxPhyGpuStepBuilder.h"

namespace infernux::physics::inxphygpu
{
using namespace detail;

bool InxPhyGpuStep::PrepareSceneFixedPipelines()
{
    if (!m_unpreparedFixedPipelines) {
        auto dispatches = m_substeps.begin;
        AppendFixedWork(dispatches, 0, HasContactReports(), m_controls.streams, BlocksForWorldCount(0));
        AppendBodyPublication(dispatches, true);
        auto &pipelines = m_unpreparedFixedPipelines.emplace();
        for (const auto &dispatch : dispatches)
            if (std::find(pipelines.begin(), pipelines.end(), dispatch.kernel) == pipelines.end())
                pipelines.push_back(dispatch.kernel);
    }
    auto &pipelines = *m_unpreparedFixedPipelines;
    pipelines.erase(std::remove_if(pipelines.begin(), pipelines.end(),
                                   [](const auto &kernel) { return kernel->TryPreparePipeline(); }),
                    pipelines.end());
    return pipelines.empty();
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
        auto dispatches = part == FixedPart::Continuing ? m_substeps.continueWindow : m_substeps.begin;
        AppendFixedWork(dispatches, 0, part == FixedPart::ContactReports, m_controls.streams, cache);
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
    const bool advancing = driving || kinematics || reporting;
    const auto width =
        (blocks ? 0 : numericalDispatches) + driving + kinematics + reporting + sweptReporting + advancing;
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
        } else {
            replay(SolverPart::Whole);
        }
        if (reporting)
            dispatches.push_back(m_reports.capture[substep]);
        if (sweptReporting)
            dispatches.push_back(m_reports.appendSwept[substep]);
        if (!stages.empty())
            append(substep, Stage::Accept);
        if (advancing && substep + 1 < m_substeps.count)
            dispatches.push_back(m_substeps.advance);
    }
    if (m_substeps.restore.kernel)
        dispatches.push_back(m_substeps.restore);
    if (m_substeps.restoreKinematics.kernel)
        dispatches.push_back(m_substeps.restoreKinematics);
    if (m_substeps.clock.kernel)
        dispatches.push_back(m_substeps.clock);
}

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
    const auto portBytes = [&host](const PhysicsDeviceBufferRange &port, uint64_t words) {
        const auto bytes = words * sizeof(float);
        const auto end = port.buffer ? std::min(port.byteEnd, port.buffer->GetByteSize()) : 0u;
        if (!port.buffer || !host.SharesServicesWith(port.buffer->GetHost()) ||
            port.buffer->GetDesc().scalarType != ComputeScalarType::Float32 || port.buffer->GetDesc().lanes != 1 ||
            port.byteOffset % sizeof(float) != 0 || port.byteOffset > end || bytes > end - port.byteOffset ||
            (port.byteOffset + bytes) / sizeof(float) > UINT32_MAX)
            throw std::invalid_argument("inxphygpu rigid exchange requires a scalar f32 port on the physics device");
        return bytes;
    };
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

        const auto &batch = *stage.bodies;
        if (batch.world >= m_controls.worlds || batch.bodies.empty())
            throw std::invalid_argument("inxphygpu rigid exchange requires enrolled bodies");
        const auto &input = batch.impulses;
        const auto &motion = batch.motion;
        const auto bytes = portBytes(input, batch.bodies.size() * uint64_t{6});
        const auto motionBytes = motion.buffer ? portBytes(motion, batch.bodies.size() * uint64_t{16}) : 0;
        uint32_t first = static_cast<uint32_t>(input.byteOffset / sizeof(float));
        uint32_t firstMotion = static_cast<uint32_t>(motion.byteOffset / sizeof(float));
        std::set<uint32_t> addressed;
        std::vector<ModelWords> rows;
        rows.reserve(batch.bodies.size());
        for (const auto body : batch.bodies) {
            if (body >= m_controls.motion.size() || m_controls.motion[body] != DynamicControl ||
                !addressed.insert(body).second)
                throw std::invalid_argument("inxphygpu rigid exchange requires distinct dynamic bodies");
            rows.push_back({batch.world, body, first, firstMotion});
            first += 6;
            firstMotion += 16;
            // Record the original motion so a rejected step also rolls back impulse-only bodies.
            if (savedBodies.emplace(batch.world, body).second)
                commands.push_back({batch.world, body, InxPhyGpuBodyCommandKind::ApplyPendingWrench});
        }
        using Usage = rhi::BufferUsageFlags;
        auto indices = std::make_shared<rhi::ComputeBuffer>(
            host, rhi::ComputeBufferDesc{rows.size() * 4, ComputeScalarType::UInt32, 1,
                                         Usage::Storage | Usage::TransferDestination});
        rhi::ComputeBufferUpdate upload{indices, 0, std::vector<uint8_t>(indices->GetByteSize())};
        std::memcpy(upload.data.data(), rows.data(), upload.data.size());
        uploads.push_back(std::move(upload));
        const auto groups = (static_cast<uint32_t>(rows.size()) - 1) / 64 + 1;
        if (motionBytes != 0) {
            auto gather = m_controls.deviceMotion;
            gather.buffers[6] = indices;
            gather.buffers[7] = motion.buffer;
            gather.proof->reads[6] = {6, 0, indices->GetByteSize()};
            gather.proof->writes.push_back({7, motion.byteOffset, motionBytes});
            gather.groupCountX = groups;
            LinearGrid(gather);
            phase.push_back(std::move(gather));
        }
        phase.insert(phase.end(), std::make_move_iterator(stage.dispatches.begin()),
                     std::make_move_iterator(stage.dispatches.end()));
        auto dispatch = m_controls.deviceImpulse;
        dispatch.buffers[6] = std::move(indices);
        dispatch.buffers[7] = input.buffer;
        dispatch.proof->reads[6] = {6, 0, dispatch.buffers[6]->GetByteSize()};
        dispatch.proof->reads[7] = {7, input.byteOffset, bytes};
        dispatch.groupCountX = groups;
        LinearGrid(dispatch);
        phase.push_back(std::move(dispatch));
    }
    return work;
}

std::shared_ptr<rhi::PreparedComputeBatch> InxPhyGpuStep::PrepareControlled(
    std::vector<InxPhyGpuBodyCommand> commands, InxPhyGpuBodyPublication publication,
    std::vector<rhi::ComputeBufferUpdate> updates, bool captureContacts,
    std::vector<InxPhyGpuJointParameterUpdate> jointUpdates, const std::vector<InxPhyGpuFixedInputUpdate> &fixedInputs,
    std::vector<InxPhyGpuFixedStageWork> projectStages, std::vector<rhi::ComputeDispatchDesc> outputDispatches,
    uint32_t fixedTicks, std::vector<rhi::ComputeBufferRead> outputReads, const std::vector<uint32_t> &enabledWorlds,
    uint32_t activeWorlds, bool statusPackedWithOutput) const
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
    if (publication == InxPhyGpuBodyPublication::None && !outputDispatches.empty())
        throw std::invalid_argument("inxphygpu fixed outputs require the final body-state writer");
    const bool replayFixed = commands.empty() && stageWork.empty();
    const bool reportContacts = captureContacts && m_reports.records;
    if (fixedTicks == 0 || (fixedTicks > 1 && captureContacts))
        throw std::logic_error("inxphygpu contact observations require a single fixed tick");
    auto &cache = BlocksForWorldCount(activeWorlds);
    if (replayFixed && !reportContacts && fixedTicks == 1 && publication == InxPhyGpuBodyPublication::None &&
        dispatches.empty() && cache.worlds == m_controls.worlds)
        return Prepare(false, std::move(updates));
    std::vector<rhi::ComputeDispatchBlockUse> blocks;
    if (replayFixed) {
        // Contact capture uses resident storage. Snapshot destinations attach afterwards and can rotate independently.
        const auto part = reportContacts ? FixedPart::ContactReports : FixedPart::Initial;
        blocks.push_back({FixedBlock(cache, part), 1, static_cast<uint32_t>(dispatches.size())});
    } else {
        const auto firstFixed = dispatches.size();
        dispatches.insert(dispatches.end(), m_substeps.begin.begin(), m_substeps.begin.end());
        const auto &streams = BodyCommandStorage(commands.size());
        const auto spanCount = AppendBodyCommands(std::move(commands), true, streams, updates, dispatches);
        AppendFixedWork(dispatches, spanCount, captureContacts, streams, cache, std::move(stageWork), &blocks);
        if (spanCount != 0) {
            auto finish = m_controls.finish;
            BindBodyCommandStreams(finish, streams, 0, spanCount);
            finish.groupCountX = (spanCount - 1) / 64 + 1;
            LinearGrid(finish);
            dispatches.push_back(std::move(finish));
        }
        LimitAdmittedDispatches(dispatches, firstFixed, cache.worlds);
    }
    if (fixedTicks > 1)
        blocks.push_back(
            {FixedBlock(cache, FixedPart::Continuing), fixedTicks - 1, static_cast<uint32_t>(dispatches.size())});
    if (publication != InxPhyGpuBodyPublication::None)
        AppendBodyPublication(dispatches, true);
    dispatches.insert(dispatches.end(), std::make_move_iterator(outputDispatches.begin()),
                      std::make_move_iterator(outputDispatches.end()));
    if (publication == InxPhyGpuBodyPublication::Cpu)
        outputReads.push_back({m_controls.states, 0, m_controls.states->GetByteSize()});
    if (publication == InxPhyGpuBodyPublication::Status && FixedStatus() && !statusPackedWithOutput)
        outputReads.push_back({m_controls.fixedStatus, 0, 2 * sizeof(uint32_t)});
    if (reportContacts)
        outputReads.push_back({m_reports.counts, m_reports.countsOffset, m_reports.countsBytes});
    auto host = m_work->GetRecipe().GetHost();
    return rhi::PrepareComputeBatch(host, std::move(updates), std::move(dispatches), std::move(outputReads), {}, blocks,
                                    rhi::ComputeBatchSignature::Omit);
}

std::shared_ptr<rhi::PreparedComputeBatch> InxPhyGpuStep::PrepareFixedStatusDetails() const
{
    const auto headers = sizeof(ModelWords) * uint64_t{m_controls.worlds};
    auto host = m_work->GetRecipe().GetHost();
    return rhi::PrepareComputeBatch(host, {}, {},
                                    {{m_controls.states, m_controls.states->GetByteSize() - headers, headers}});
}

std::shared_ptr<rhi::PreparedComputeBatch>
InxPhyGpuStep::PrepareEdits(std::vector<InxPhyGpuBodyCommand> commands,
                            std::vector<InxPhyGpuJointParameterUpdate> jointUpdates,
                            std::vector<rhi::ComputeBufferUpdate> updates) const
{
    if (!m_controls.states)
        throw std::logic_error("inxphygpu step has no rigid body control layout");
    AppendJointEdits(updates, std::move(jointUpdates));
    std::vector<rhi::ComputeDispatchDesc> dispatches;
    if (!commands.empty()) {
        const auto &streams = BodyCommandStorage(commands.size());
        AppendBodyCommands(std::move(commands), false, streams, updates, dispatches);
        AppendBodyPublication(dispatches, false);
    }
    auto host = m_work->GetRecipe().GetHost();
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
            kind == InxPhyGpuBodyCommandKind::ApplyPendingWrench;
        const auto drive =
            move && command.poseFlags == InxPhyGpuPoseCommandFlags::TemporaryStatic ? StaticControl : KinematicControl;
        if (command.world >= m_controls.worlds || motion == Uncontrolled || (move && motion != drive) ||
            (dynamic && motion != DynamicControl) ||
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

std::shared_ptr<rhi::PreparedComputeBatch>
InxPhyGpuStep::PrepareContactReports(const std::vector<uint32_t> &counts) const
{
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

} // namespace infernux::physics::inxphygpu
