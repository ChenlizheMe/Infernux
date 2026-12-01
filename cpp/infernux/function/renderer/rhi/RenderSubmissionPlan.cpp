#include "RenderSubmissionPlan.h"

#include <algorithm>
#include <unordered_map>

namespace infernux::rhi
{

namespace
{

bool SameBatchIdentity(const SubmissionBatch &batch, const SubmissionWorkItem &item) noexcept
{
    return batch.device == item.device && batch.queue == item.queue && batch.domain == item.domain &&
           batch.view == item.view;
}

bool CoversWaitStages(PipelineStage existing, PipelineStage required) noexcept
{
    // A wait with no explicit stage is lowered conservatively by the queue.
    if (existing == PipelineStage::None || HasAny(existing, PipelineStage::AllCommands))
        return true;
    if (required == PipelineStage::None || HasAny(required, PipelineStage::AllCommands))
        return false;
    if (HasAny(existing, PipelineStage::AllGraphics))
        existing = existing | PipelineStage::DrawIndirect | PipelineStage::VertexInput | PipelineStage::VertexShader |
                   PipelineStage::FragmentShader | PipelineStage::EarlyDepth | PipelineStage::LateDepth |
                   PipelineStage::ColorOutput;
    return (existing & required) == required;
}

PipelineStage MergeWaitStages(PipelineStage first, PipelineStage second) noexcept
{
    return first == PipelineStage::None || second == PipelineStage::None ? PipelineStage::None : first | second;
}

} // namespace

void SubmissionPlanComposer::Reset(uint32_t firstWorkItemId) noexcept
{
    m_nextWorkItemId = firstWorkItemId;
    m_workItems.clear();
}

uint32_t SubmissionPlanComposer::AddWork(DeviceId device, QueueRole queue, SubmissionDomain domain, RenderViewId view,
                                         PipelineStage waitStages, std::vector<uint32_t> dependencies,
                                         bool forceBatchBoundary, std::string diagnosticName)
{
    const uint32_t id = m_nextWorkItemId++;
    m_workItems.push_back({id, device, queue, domain, view, waitStages, std::move(dependencies), forceBatchBoundary,
                           std::move(diagnosticName)});
    return id;
}

ComposedSubmissionRange SubmissionPlanComposer::Append(const SubmissionPlan &source,
                                                       const std::vector<uint32_t> &externalDependencies)
{
    ComposedSubmissionRange result;
    if (source.batches.empty())
        return result;

    result.workItems.resize(source.batches.size());
    for (size_t index = 0; index < source.batches.size(); ++index) {
        result.workItems[index] = m_nextWorkItemId++;
    }

    std::vector<bool> hasInternalPredecessor(source.batches.size(), false);
    std::vector<bool> hasInternalConsumer(source.batches.size(), false);
    for (size_t index = 0; index < source.batches.size(); ++index) {
        const SubmissionBatch &batch = source.batches[index];
        std::vector<uint32_t> dependencies;
        std::vector<PipelineStage> dependencyWaitStages;
        dependencies.reserve(batch.waitsFor.size() + externalDependencies.size() + 1);
        dependencyWaitStages.reserve(dependencies.capacity());
        if (batch.queuePredecessor != InvalidSubmissionBatchIndex && batch.queuePredecessor < source.batches.size()) {
            dependencies.push_back(result.workItems[batch.queuePredecessor]);
            dependencyWaitStages.push_back(PipelineStage::None);
            hasInternalPredecessor[index] = true;
            hasInternalConsumer[batch.queuePredecessor] = true;
        }

        for (const SubmissionBatchDependency &dependency : batch.waitsFor) {
            if (dependency.sourceBatch >= source.batches.size())
                continue;
            const uint32_t sourceWorkItem = result.workItems[dependency.sourceBatch];
            const auto prior = std::find(dependencies.begin(), dependencies.end(), sourceWorkItem);
            if (prior == dependencies.end()) {
                dependencies.push_back(sourceWorkItem);
                dependencyWaitStages.push_back(dependency.waitStages);
            } else {
                auto &stages = dependencyWaitStages[prior - dependencies.begin()];
                stages = MergeWaitStages(stages, dependency.waitStages);
            }
            hasInternalPredecessor[index] = true;
            hasInternalConsumer[dependency.sourceBatch] = true;
        }

        if (!hasInternalPredecessor[index]) {
            dependencies.insert(dependencies.end(), externalDependencies.begin(), externalDependencies.end());
            // These dependencies precede the whole graph (including ownership
            // acquires and initial image transitions), not just shader work.
            dependencyWaitStages.resize(dependencies.size(), PipelineStage::AllCommands);
            result.roots.push_back(result.workItems[index]);
        }

        m_workItems.push_back({result.workItems[index], batch.device, batch.queue, batch.domain, batch.view,
                               PipelineStage::AllCommands, std::move(dependencies), true, batch.diagnosticName,
                               std::move(dependencyWaitStages)});
    }

    for (size_t index = 0; index < source.batches.size(); ++index) {
        if (!hasInternalConsumer[index])
            result.terminals.push_back(result.workItems[index]);
    }
    return result;
}

bool SubmissionPlanComposer::Build(SubmissionPlan &output, std::string &error) const
{
    return BuildSubmissionPlan(m_workItems, output, error);
}

bool BuildSubmissionPlan(const std::vector<SubmissionWorkItem> &workItems, SubmissionPlan &output, std::string &error)
{
    output.Clear();
    error.clear();
    if (workItems.empty())
        return true;

    std::unordered_map<uint32_t, uint32_t> itemToBatch;
    itemToBatch.reserve(workItems.size());
    std::unordered_map<uint64_t, uint32_t> previousQueueBatch;
    std::vector<SubmissionBatchDependency> waits;

    for (const SubmissionWorkItem &item : workItems) {
        if (item.device == InvalidDeviceId) {
            error = "submission work item " + std::to_string(item.id) + " has no device";
            output.Clear();
            return false;
        }
        if (item.queue == QueueRole::Count) {
            error = "submission work item " + std::to_string(item.id) + " has an invalid queue role";
            output.Clear();
            return false;
        }
        if (itemToBatch.find(item.id) != itemToBatch.end()) {
            error = "duplicate submission work item id " + std::to_string(item.id);
            output.Clear();
            return false;
        }
        const bool hasDependencyStages = !item.dependencyWaitStages.empty();
        if (hasDependencyStages && item.dependencyWaitStages.size() != item.dependencies.size()) {
            error = "submission work item " + std::to_string(item.id) + " has mismatched dependency stages";
            output.Clear();
            return false;
        }

        waits.clear();
        for (size_t index = 0; index < item.dependencies.size(); ++index) {
            const uint32_t dependencyId = item.dependencies[index];
            const auto sourceMapping = itemToBatch.find(dependencyId);
            if (sourceMapping == itemToBatch.end()) {
                error = "submission work item " + std::to_string(item.id) + " depends on unknown or later item " +
                        std::to_string(dependencyId);
                output.Clear();
                return false;
            }
            const auto source = sourceMapping->second;
            const auto &sourceBatch = output.batches[source];
            if (sourceBatch.device != item.device) {
                error = "submission dependency " + std::to_string(dependencyId) + " -> " + std::to_string(item.id) +
                        " crosses devices without an explicit transfer";
                output.Clear();
                return false;
            }
            if (sourceBatch.queue == item.queue)
                continue;
            const auto stages = hasDependencyStages ? item.dependencyWaitStages[index] : item.waitStages;
            const auto existing = std::find_if(waits.begin(), waits.end(),
                                               [source](const auto &wait) { return wait.sourceBatch == source; });
            if (existing == waits.end())
                waits.push_back({source, stages});
            else
                existing->waitStages = MergeWaitStages(existing->waitStages, stages);
        }

        // A later pass must not broaden the wait in front of earlier work.
        const auto requiresNewWait = [&](const SubmissionBatch &batch) {
            return std::any_of(waits.begin(), waits.end(), [&](const auto &wait) {
                return std::none_of(batch.waitsFor.begin(), batch.waitsFor.end(), [&](const auto &existing) {
                    return existing.sourceBatch == wait.sourceBatch &&
                           CoversWaitStages(existing.waitStages, wait.waitStages);
                });
            });
        };
        if (output.batches.empty() || item.forceBatchBoundary || !SameBatchIdentity(output.batches.back(), item) ||
            requiresNewWait(output.batches.back())) {
            SubmissionBatch batch;
            batch.index = static_cast<uint32_t>(output.batches.size());
            batch.device = item.device;
            batch.queue = item.queue;
            batch.domain = item.domain;
            batch.view = item.view;
            batch.waitsFor = waits;

            const uint64_t queueKey = (static_cast<uint64_t>(item.device) << 8u) | static_cast<uint64_t>(item.queue);
            const auto previous = previousQueueBatch.find(queueKey);
            if (previous != previousQueueBatch.end())
                batch.queuePredecessor = previous->second;
            previousQueueBatch[queueKey] = batch.index;
            output.batches.push_back(std::move(batch));
        }

        SubmissionBatch &targetBatch = output.batches.back();
        targetBatch.workItems.push_back(item.id);
        if (!item.diagnosticName.empty()) {
            if (!targetBatch.diagnosticName.empty())
                targetBatch.diagnosticName += '|';
            targetBatch.diagnosticName += item.diagnosticName;
        }
        itemToBatch.emplace(item.id, targetBatch.index);
    }

    return true;
}

SubmissionPlanStatistics AnalyzeSubmissionPlan(const SubmissionPlan &plan)
{
    SubmissionPlanStatistics result;
    result.batchCount = static_cast<uint32_t>(plan.batches.size());
    const size_t count = plan.batches.size();
    for (const auto &batch : plan.batches) {
        switch (batch.queue) {
        case QueueRole::Graphics:
            ++result.graphicsBatchCount;
            break;
        case QueueRole::Compute:
            ++result.computeBatchCount;
            break;
        case QueueRole::Transfer:
            ++result.transferBatchCount;
            break;
        default:
            break;
        }
        result.crossQueueDependencyCount += static_cast<uint32_t>(batch.waitsFor.size());
    }
    if (!result.computeBatchCount || !result.graphicsBatchCount)
        return result;

    std::vector<std::vector<bool>> ancestors(count, std::vector<bool>(count, false));
    const auto inherit = [&](size_t batchIndex, uint32_t predecessor) {
        if (predecessor >= batchIndex)
            return;
        ancestors[batchIndex][predecessor] = true;
        for (size_t ancestor = 0; ancestor < predecessor; ++ancestor)
            ancestors[batchIndex][ancestor] = ancestors[batchIndex][ancestor] || ancestors[predecessor][ancestor];
    };
    for (size_t index = 0; index < count; ++index) {
        const auto &batch = plan.batches[index];
        inherit(index, batch.queuePredecessor);
        for (const SubmissionBatchDependency &dependency : batch.waitsFor)
            inherit(index, dependency.sourceBatch);
    }

    for (size_t compute = 0; compute < count; ++compute) {
        if (plan.batches[compute].queue != QueueRole::Compute)
            continue;
        for (size_t graphics = 0; graphics < count; ++graphics) {
            if (plan.batches[graphics].queue != QueueRole::Graphics)
                continue;
            if (!ancestors[compute][graphics] && !ancestors[graphics][compute])
                ++result.unorderedComputeGraphicsPairCount;
        }
    }
    return result;
}

} // namespace infernux::rhi
