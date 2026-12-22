#pragma once

#include <function/renderer/host/RendererBackendHost.h>
#include <function/renderer/rhi/RenderStatistics.h>
#include <function/renderer/rhi/RenderSubmissionPlan.h>
#include <function/renderer/vk/VulkanSubmissionWaits.h>
#include <vulkan/vulkan_core.h>

#include <array>
#include <cstdint>
#include <functional>
#include <memory>
#include <string>
#include <type_traits>
#include <unordered_map>
#include <utility>
#include <vector>

namespace infernux
{
struct GraphPreviousFrameWaits;
}

namespace infernux::vk
{

/// Vulkan recording companion for the backend-neutral SubmissionPlanComposer.
/// Every task owns one recorder, while imported RenderGraphs retain their
/// compiler-produced batch boundaries and queue-ownership transitions.
class VulkanFrameSubmission final : public rhi::FrameSubmissionHost
{
  public:
    using Recorder = std::function<bool(VkCommandBuffer)>;
    using QueueCompletions = std::array<rhi::SubmissionTicket, static_cast<size_t>(rhi::QueueRole::Count)>;

    void Reset(uint32_t firstWorkItemId = 1);
    void SetPreviousQueueCompletions(const QueueCompletions &tickets) noexcept
    {
        m_previousQueueCompletions = tickets;
    }
    void Retain(std::shared_ptr<void> owner) override;
    [[nodiscard]] std::vector<std::shared_ptr<void>> TakeResourceOwners();
    void OnAccepted(std::function<void(rhi::SubmissionTicket)> publish) override;
    void PublishAccepted(rhi::SubmissionTicket ticket);
    void OnWorkAccepted(uint32_t workItem, std::function<void(rhi::SubmissionTicket)> publish) override;
    void PublishWorkAccepted(const rhi::SubmissionPlan &plan, const std::vector<rhi::SubmissionTicket> &batchTickets,
                             size_t acceptedCount);
    [[nodiscard]] std::vector<uint8_t> PublishedBatches(const rhi::SubmissionPlan &plan) const;
    [[nodiscard]] size_t WorkPublicationCount() const noexcept
    {
        size_t count = 0;
        for (const auto &[work, callbacks] : m_workPublications)
            count += callbacks.size();
        return count;
    }
    void DiscardPublications() noexcept;

    /// Attach an accepted producer to this exact work's actual batch. A recorder
    /// may add it after admission; no wait is imposed on unrecorded operations.
    void Require(uint32_t workItem, rhi::SubmissionTicket producer, rhi::PipelineStage stages);

    [[nodiscard]] uint32_t AddWork(rhi::DeviceId device, rhi::QueueRole queue, rhi::SubmissionDomain domain,
                                   rhi::RenderViewId view, rhi::PipelineStage waitStages,
                                   std::vector<uint32_t> dependencies, WorkRecorder recorder,
                                   std::string diagnosticName = {}) override;

    [[nodiscard]] uint32_t AddVulkanWork(rhi::DeviceId device, rhi::QueueRole queue, rhi::SubmissionDomain domain,
                                         rhi::RenderViewId view, rhi::PipelineStage waitStages,
                                         std::vector<uint32_t> dependencies, Recorder recorder,
                                         std::string diagnosticName = {});

    template <typename Fn, std::enable_if_t<std::is_invocable_r_v<bool, Fn, VkCommandBuffer> &&
                                                !std::is_invocable_r_v<bool, Fn, rhi::CommandRecordingHandle>,
                                            int> = 0>
    [[nodiscard]] uint32_t AddWork(rhi::DeviceId device, rhi::QueueRole queue, rhi::SubmissionDomain domain,
                                   rhi::RenderViewId view, rhi::PipelineStage waitStages,
                                   std::vector<uint32_t> dependencies, Fn &&recorder, std::string diagnosticName = {})
    {
        return AddVulkanWork(device, queue, domain, view, waitStages, std::move(dependencies),
                             Recorder(std::forward<Fn>(recorder)), std::move(diagnosticName));
    }

    [[nodiscard]] rhi::ComposedSubmissionRange
    AppendGraphBatches(const rhi::SubmissionPlan &source, const std::vector<uint32_t> &externalDependencies,
                       const std::function<GraphPreviousFrameWaits(uint32_t)> &previousFrameWait, GraphBatchHook record,
                       GraphBatchHook beforeBatch = {}, GraphCompletionHook afterGraph = {},
                       std::shared_ptr<rhi::RenderStatistics> statistics = {});

    [[nodiscard]] rhi::ComposedSubmissionRange
    AppendSceneGraph(SceneRenderGraph &graph, const std::vector<uint32_t> &externalDependencies = {},
                     GraphBatchHook beforeBatch = {}, GraphCompletionHook afterGraph = {},
                     std::shared_ptr<rhi::RenderStatistics> statistics = {}) override;

    [[nodiscard]] bool Build(rhi::SubmissionPlan &output, std::string &error) const;
    [[nodiscard]] bool RecordBatch(const rhi::SubmissionPlan &plan, uint32_t batchIndex,
                                   VkCommandBuffer commandBuffer) const;

    [[nodiscard]] uint32_t LastWork(rhi::QueueRole queue) const noexcept;
    [[nodiscard]] size_t WorkCount() const noexcept
    {
        return m_recorders.size();
    }

  private:
    rhi::SubmissionPlanComposer m_composer;
    std::unordered_map<uint32_t, Recorder> m_recorders;
    std::unordered_map<uint32_t, SubmissionReads> m_workReads;
    std::unordered_map<uint32_t, SubmissionReads> m_workResidentWrites;
    std::vector<std::shared_ptr<void>> m_resourceOwners;
    std::vector<std::function<void(rhi::SubmissionTicket)>> m_publications;
    std::unordered_map<uint32_t, std::vector<std::function<void(rhi::SubmissionTicket)>>> m_workPublications;
    std::array<uint32_t, static_cast<size_t>(rhi::QueueRole::Count)> m_lastWork{};
    QueueCompletions m_previousQueueCompletions{};
};

} // namespace infernux::vk
