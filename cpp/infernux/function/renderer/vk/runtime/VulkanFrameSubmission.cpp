#include "VulkanFrameSubmission.h"
#include <function/renderer/RenderGraphQueueOwnership.h>
#include <function/renderer/SceneRenderGraph.h>
#include <function/renderer/vk/RenderStatisticsScope.h>
#include <function/renderer/vk/RhiVulkanTypes.h>

#include <algorithm>
#include <chrono>
#include <core/error/InxError.h>
#include <stdexcept>

namespace infernux::vk
{

void VulkanFrameSubmission::Reset(uint32_t firstWorkItemId)
{
    m_composer.Reset(firstWorkItemId);
    m_recorders.clear();
    m_workReads.clear();
    m_workResidentWrites.clear();
    m_resourceOwners.clear();
    m_publications.clear();
    m_workPublications.clear();
    m_lastWork.fill(0);
    m_previousQueueCompletions = {};
}

void VulkanFrameSubmission::Retain(std::shared_ptr<void> owner)
{
    if (owner)
        m_resourceOwners.push_back(std::move(owner));
}

std::vector<std::shared_ptr<void>> VulkanFrameSubmission::TakeResourceOwners()
{
    auto owners = std::move(m_resourceOwners);
    m_resourceOwners.clear();
    return owners;
}

void VulkanFrameSubmission::OnAccepted(std::function<void(rhi::SubmissionTicket)> publish)
{
    m_publications.push_back(std::move(publish));
}

void VulkanFrameSubmission::PublishAccepted(rhi::SubmissionTicket ticket)
{
    for (auto &publish : m_publications)
        publish(ticket);
    m_publications.clear();
}

void VulkanFrameSubmission::OnWorkAccepted(uint32_t workItem, std::function<void(rhi::SubmissionTicket)> publish)
{
    if (!workItem || !publish)
        throw std::invalid_argument("Work publication needs a real work item and callback");
    m_workPublications[workItem].push_back(std::move(publish));
}

std::vector<uint8_t> VulkanFrameSubmission::PublishedBatches(const rhi::SubmissionPlan &plan) const
{
    std::vector<uint8_t> published(plan.batches.size());
    for (size_t i = 0; i < plan.batches.size(); ++i) {
        const auto &work = plan.batches[i].workItems;
        published[i] = std::any_of(work.begin(), work.end(), [this](uint32_t id) {
            return m_workPublications.find(id) != m_workPublications.end();
        });
    }
    return published;
}

void VulkanFrameSubmission::PublishWorkAccepted(const rhi::SubmissionPlan &plan,
                                                const std::vector<rhi::SubmissionTicket> &tickets, size_t acceptedCount)
{
    if (acceptedCount == 0) {
        m_workPublications.clear();
        return;
    }
    if (tickets.size() != plan.batches.size())
        throw std::logic_error("Accepted batch tickets do not match the submitted plan");
    if (acceptedCount > plan.batches.size())
        throw std::logic_error("Accepted work prefix exceeds the actual plan");
    for (size_t index = 0; index < acceptedCount; ++index)
        for (const auto work : plan.batches[index].workItems)
            if (const auto found = m_workPublications.find(work); found != m_workPublications.end()) {
                for (auto &publish : found->second)
                    publish(tickets[index]);
                m_workPublications.erase(found);
            }
    if (acceptedCount == plan.batches.size() && !m_workPublications.empty())
        throw std::logic_error("Accepted output publication work was omitted from the submitted plan");
    m_workPublications.clear(); // Unaccepted reservations publish nothing.
}

void VulkanFrameSubmission::DiscardPublications() noexcept
{
    m_publications.clear();
    m_workPublications.clear();
}

void VulkanFrameSubmission::Require(uint32_t workItem, rhi::SubmissionTicket producer, rhi::PipelineStage stages)
{
    if (producer.IsValid())
        m_workReads[workItem].Add(producer, rhi::ToVkPipelineStages(stages));
}

uint32_t VulkanFrameSubmission::AddWork(rhi::DeviceId device, rhi::QueueRole queue, rhi::SubmissionDomain domain,
                                        rhi::RenderViewId view, rhi::PipelineStage waitStages,
                                        std::vector<uint32_t> dependencies, WorkRecorder recorder,
                                        std::string diagnosticName)
{
    Recorder vkRecorder;
    if (recorder) {
        vkRecorder = [recorder = std::move(recorder)](VkCommandBuffer cmd) {
            return recorder(rhi::CommandRecordingHandle{cmd});
        };
    }
    return AddVulkanWork(device, queue, domain, view, waitStages, std::move(dependencies), std::move(vkRecorder),
                         std::move(diagnosticName));
}

uint32_t VulkanFrameSubmission::AddVulkanWork(rhi::DeviceId device, rhi::QueueRole queue, rhi::SubmissionDomain domain,
                                              rhi::RenderViewId view, rhi::PipelineStage waitStages,
                                              std::vector<uint32_t> dependencies, Recorder recorder,
                                              std::string diagnosticName)
{
    const uint32_t workItem = m_composer.AddWork(device, queue, domain, view, waitStages, std::move(dependencies), true,
                                                 std::move(diagnosticName));
    if (recorder)
        m_recorders.emplace(workItem, std::move(recorder));
    if (queue != rhi::QueueRole::Count)
        m_lastWork[static_cast<size_t>(queue)] = workItem;
    return workItem;
}

rhi::ComposedSubmissionRange VulkanFrameSubmission::AppendSceneGraph(SceneRenderGraph &graph,
                                                                     const std::vector<uint32_t> &externalDependencies,
                                                                     GraphBatchHook beforeBatch,
                                                                     GraphCompletionHook afterGraph,
                                                                     std::shared_ptr<rhi::RenderStatistics> statistics)
{
    const auto *plan = graph.GetCompiledSubmissionPlan();
    if (!plan)
        return {};
    auto range = AppendGraphBatches(
        *plan, externalDependencies, [&graph](uint32_t batch) { return graph.GetPreviousFrameWaits(batch); },
        [&graph](uint32_t batch, rhi::CommandRecordingHandle command) {
            return graph.RecordSubmissionBatch(batch, command);
        },
        std::move(beforeBatch), std::move(afterGraph), std::move(statistics));
    for (uint32_t batch = 0; batch < range.workItems.size(); ++batch)
        for (const auto &read : graph.GetBufferReadDependencies(batch))
            m_workResidentWrites[range.workItems[batch]].Add(read.producer, rhi::ToVkPipelineStages(read.stages));
    return range;
}

rhi::ComposedSubmissionRange VulkanFrameSubmission::AppendGraphBatches(
    const rhi::SubmissionPlan &source, const std::vector<uint32_t> &externalDependencies,
    const std::function<GraphPreviousFrameWaits(uint32_t)> &previousFrameWait, GraphBatchHook record,
    GraphBatchHook beforeBatch, GraphCompletionHook afterGraph, std::shared_ptr<rhi::RenderStatistics> statistics)
{
    rhi::ComposedSubmissionRange range = m_composer.Append(source, externalDependencies);
    for (size_t batchIndex = 0; batchIndex < range.workItems.size(); ++batchIndex) {
        const uint32_t workItem = range.workItems[batchIndex];
        const auto waits = previousFrameWait(static_cast<uint32_t>(batchIndex));
        for (const auto producer : m_previousQueueCompletions) {
            if (!producer.IsValid())
                continue;
            if (const auto stages = waits.For(producer.queue); stages != rhi::PipelineStage::None)
                Require(workItem, producer, stages);
        }
        m_recorders.emplace(workItem, [record, batchIndex, batchCount = range.workItems.size(), beforeBatch, afterGraph,
                                       statistics](VkCommandBuffer cmd) {
            using Clock = std::chrono::steady_clock;
            const auto start = statistics ? Clock::now() : Clock::time_point{};
            const rhi::CommandRecordingHandle command{cmd};
            const auto index = static_cast<uint32_t>(batchIndex);
            if (beforeBatch && !beforeBatch(index, command))
                return false;
            const RenderStatisticsScope scope(cmd, statistics.get());
            if (!record(index, command))
                return false;
            const bool completed = batchIndex + 1 != batchCount || !afterGraph || afterGraph(command);
            if (statistics)
                statistics->commandRecordingMs +=
                    std::chrono::duration<double, std::milli>(Clock::now() - start).count();
            return completed;
        });
        const auto queue = source.batches[batchIndex].queue;
        if (queue != rhi::QueueRole::Count)
            m_lastWork[static_cast<size_t>(queue)] = workItem;
    }
    return range;
}

bool VulkanFrameSubmission::Build(rhi::SubmissionPlan &output, std::string &error) const
{
    return m_composer.Build(output, error);
}

bool VulkanFrameSubmission::RecordBatch(const rhi::SubmissionPlan &plan, uint32_t batchIndex,
                                        VkCommandBuffer commandBuffer) const
{
    if (batchIndex >= plan.batches.size() || commandBuffer == VK_NULL_HANDLE)
        return false;
    for (const uint32_t workItem : plan.batches[batchIndex].workItems) {
        const auto recorder = m_recorders.find(workItem);
        if (recorder == m_recorders.end()) {
            INXLOG_ERROR("VulkanFrameSubmission has no recorder for work item ", workItem);
            return false;
        }
        if (const auto found = m_workResidentWrites.find(workItem); found != m_workResidentWrites.end())
            SubmissionReadScope::RequireVisibleWrites(commandBuffer, found->second);
        if (!recorder->second(commandBuffer))
            return false;
        if (const auto found = m_workReads.find(workItem); found != m_workReads.end()) {
            auto *reads = SubmissionReadScope::Current(commandBuffer);
            if (!reads)
                throw std::logic_error("Work producer requires the active submission recording scope");
            reads->Add(found->second, 0);
        }
    }
    return true;
}

uint32_t VulkanFrameSubmission::LastWork(rhi::QueueRole queue) const noexcept
{
    if (queue == rhi::QueueRole::Count)
        return 0;
    return m_lastWork[static_cast<size_t>(queue)];
}

} // namespace infernux::vk
