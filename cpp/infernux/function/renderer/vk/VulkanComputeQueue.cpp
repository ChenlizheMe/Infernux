#include "VulkanComputeQueue.h"
#include "RhiVulkanTypes.h"
#include "VkDeviceContext.h"
#include "VulkanQueueManager.h"
#include "VulkanRhiDevice.h"
#include <algorithm>
#include <chrono>
#include <exception>
#include <mutex>
#include <stdexcept>

namespace infernux::vk
{

class VulkanComputeReplayPool
{
  public:
    VulkanComputeReplayPool(VkDevice device, uint32_t family) : device(device)
    {
        VkCommandPoolCreateInfo info{VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO};
        info.queueFamilyIndex = family;
        if (vkCreateCommandPool(device, &info, nullptr, &pool) != VK_SUCCESS)
            throw std::runtime_error("Failed to create Vulkan compute replay command pool");
    }

    ~VulkanComputeReplayPool()
    {
        Close();
    }

    void Close() noexcept
    {
        std::lock_guard lock(mutex);
        if (pool != VK_NULL_HANDLE) {
            vkDestroyCommandPool(device, pool, nullptr);
            pool = VK_NULL_HANDLE;
        }
    }

    VkDevice device;
    VkCommandPool pool = VK_NULL_HANDLE;
    std::mutex mutex;
};

namespace
{
class VulkanRecordedCompute final : public rhi::RecordedComputeCommands
{
  public:
    explicit VulkanRecordedCompute(const std::shared_ptr<VulkanComputeReplayPool> &owner) : owner(owner)
    {
    }

    ~VulkanRecordedCompute() override
    {
        if (auto pool = owner.lock(); pool && commands != VK_NULL_HANDLE) {
            std::lock_guard lock(pool->mutex);
            if (pool->pool != VK_NULL_HANDLE)
                vkFreeCommandBuffers(pool->device, pool->pool, 1, &commands);
        }
    }

    std::weak_ptr<VulkanComputeReplayPool> owner;
    VkCommandBuffer commands = VK_NULL_HANDLE;
};

class RecordingContext final : public rhi::ComputeRecordingContext
{
  public:
    RecordingContext(VkDeviceContext &device, VkCommandBuffer commands, VulkanQueueManager &queues,
                     VulkanSubmissionExecutor::ExternalSync &sync, std::shared_ptr<VulkanComputeReplayPool> &replay)
        : m_device(device), m_commands(commands), m_queues(queues), m_sync(sync), m_replay(replay)
    {
        auto &rhi = device.GetRhiDevice();
        m_compute = rhi.MakeComputeCommandEncoder(m_computeContext, commands);
        m_transfer = rhi.MakeTransferCommandEncoder(m_transferContext, commands);
    }
    rhi::ComputeCommandEncoder Compute() override
    {
        return m_compute;
    }
    rhi::TransferCommandEncoder Transfer() override
    {
        return m_transfer;
    }
    void Require(rhi::SubmissionTicket producer) override
    {
        if (!producer.IsValid())
            return;
        const auto point = m_queues.DependencyFor(producer, rhi::QueueRole::Compute);
        if (point.semaphore == VK_NULL_HANDLE)
            return;
        const auto found = std::find_if(m_sync.producers.begin(), m_sync.producers.end(),
                                        [&](const auto &wait) { return wait.timeline == point.semaphore; });
        if (found == m_sync.producers.end())
            m_sync.producers.push_back({point.semaphore, point.value});
        else
            found->value = (std::max)(found->value, point.value);
    }
    void PipelineBarrier(rhi::PipelineStage source, rhi::Access sourceAccess, rhi::PipelineStage destination,
                         rhi::Access destinationAccess) override
    {
        VkMemoryBarrier barrier{VK_STRUCTURE_TYPE_MEMORY_BARRIER};
        barrier.srcAccessMask = rhi::ToVkAccessFlags(sourceAccess);
        barrier.dstAccessMask = rhi::ToVkAccessFlags(destinationAccess);
        vkCmdPipelineBarrier(m_commands, rhi::ToVkPipelineStages(source, VK_PIPELINE_STAGE_ALL_COMMANDS_BIT),
                             rhi::ToVkPipelineStages(destination, VK_PIPELINE_STAGE_ALL_COMMANDS_BIT), 0, 1, &barrier,
                             0, nullptr, 0, nullptr);
    }
    bool SupportsComputeReplay() const noexcept override
    {
        return true;
    }
    bool ExecuteComputeCommands(std::shared_ptr<rhi::RecordedComputeCommands> &commands,
                                const Recorder &record) override
    {
        if (!m_replay)
            m_replay = std::make_shared<VulkanComputeReplayPool>(m_device.GetDevice(),
                                                                 m_queues.GetSnapshot(rhi::QueueRole::Compute).family);
        auto cached = std::dynamic_pointer_cast<VulkanRecordedCompute>(commands);
        if (!cached || cached->owner.lock() != m_replay) {
            auto next = std::make_shared<VulkanRecordedCompute>(m_replay);
            // Command pools are externally synchronized, including recording
            // and release by fence-owned resources.
            std::lock_guard lock(m_replay->mutex);
            VkCommandBufferAllocateInfo allocation{VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO};
            allocation.commandPool = m_replay->pool;
            allocation.level = VK_COMMAND_BUFFER_LEVEL_SECONDARY;
            allocation.commandBufferCount = 1;
            if (vkAllocateCommandBuffers(m_replay->device, &allocation, &next->commands) != VK_SUCCESS)
                throw std::runtime_error("Failed to allocate Vulkan compute replay commands");
            VkCommandBufferInheritanceInfo inheritance{VK_STRUCTURE_TYPE_COMMAND_BUFFER_INHERITANCE_INFO};
            VkCommandBufferBeginInfo begin{VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO};
            begin.flags = VK_COMMAND_BUFFER_USAGE_SIMULTANEOUS_USE_BIT;
            begin.pInheritanceInfo = &inheritance;
            if (vkBeginCommandBuffer(next->commands, &begin) != VK_SUCCESS)
                throw std::runtime_error("Failed to begin Vulkan compute replay recording");
            RecordingContext secondary(m_device, next->commands, m_queues, m_sync, m_replay);
            if (!record(secondary))
                return false;
            if (vkEndCommandBuffer(next->commands) != VK_SUCCESS)
                throw std::runtime_error("Failed to finish Vulkan compute replay recording");
            cached = std::move(next);
        }
        commands = cached;
        vkCmdExecuteCommands(m_commands, 1, &cached->commands);
        m_computeContext.ResetBindingState();
        return true;
    }

  private:
    VkDeviceContext &m_device;
    VkCommandBuffer m_commands;
    VulkanQueueManager &m_queues;
    VulkanSubmissionExecutor::ExternalSync &m_sync;
    std::shared_ptr<VulkanComputeReplayPool> &m_replay;
    VulkanComputeCommandContext m_computeContext;
    VulkanTransferCommandContext m_transferContext;
    rhi::ComputeCommandEncoder m_compute;
    rhi::TransferCommandEncoder m_transfer;
};
} // namespace

VulkanComputeQueue::VulkanComputeQueue() = default;

VulkanComputeQueue::~VulkanComputeQueue()
{
    Destroy();
}

bool VulkanComputeQueue::Initialize(VkDeviceContext &context, VulkanQueueManager &queues, uint32_t slots)
{
    if (IsInitialized() || !slots || !context.IsValid() || queues.GetDeviceId() != context.GetDeviceId())
        return false;
    m_context = &context;
    m_queues = &queues;
    m_slots.resize(slots);
    std::string error;
    if (!rhi::BuildSubmissionPlan({{0,
                                    context.GetDeviceId(),
                                    rhi::QueueRole::Compute,
                                    rhi::SubmissionDomain::Background,
                                    rhi::InvalidRenderViewId,
                                    rhi::PipelineStage::ComputeShader,
                                    {}}},
                                  m_plan, error)) {
        Destroy();
        return false;
    }
    if (!m_executor.Initialize(context, queues, slots)) {
        Destroy();
        return false;
    }
    VkFenceCreateInfo info{VK_STRUCTURE_TYPE_FENCE_CREATE_INFO};
    for (auto &slot : m_slots) {
        if (vkCreateFence(context.GetDevice(), &info, nullptr, &slot.fence) != VK_SUCCESS) {
            Destroy();
            return false;
        }
    }
    (void)SetProfilingEnabled(true); // Optional query resources are cold, never created by the frame owner.
    return true;
}

void VulkanComputeQueue::Destroy() noexcept
{
    if (!m_context)
        return;
    for (uint32_t i = 0; i < m_slots.size(); ++i) {
        auto &slot = m_slots[i];
        if (slot.ticket.IsValid() &&
            vkWaitForFences(m_context->GetDevice(), 1, &slot.fence, VK_TRUE, UINT64_MAX) == VK_SUCCESS)
            Complete(i);
        if (slot.fence != VK_NULL_HANDLE)
            vkDestroyFence(m_context->GetDevice(), slot.fence, nullptr);
    }
    m_timestamps.reset();
    m_executor.Destroy();
    if (m_replayPool)
        m_replayPool->Close();
    m_replayPool.reset();
    m_slots.clear();
    m_plan.Clear();
    m_context = nullptr;
    m_queues = nullptr;
    m_next = 0;
    m_completed = 0;
    m_lastSubmission = {};
}

void VulkanComputeQueue::Complete(uint32_t index)
{
    auto &slot = m_slots[index];
    const auto timing = m_timestamps ? m_timestamps->CollectCompletedFrame(index) : std::nullopt;
    m_executor.CompleteFrame(index);
    m_queues->CompleteCompletionEpoch(slot.epoch);
    m_completed = (std::max)(m_completed, slot.ticket.serial);
    slot.ticket = {};
    slot.epoch = rhi::InvalidSubmissionSerial;
    if (timing) {
        if (const auto *sample = timing->Find("compute_submission")) {
            RecordGpuProfiledSubmission(sample->milliseconds);
            if (slot.resources.receipt)
                slot.resources.receipt->deviceNanoseconds = sample->milliseconds * 1.0e6;
        }
    }
    // Publish completion before releasing owners whose older tickets may be queried.
    if (slot.resources.receipt)
        slot.resources.receipt->complete = true;
    slot.resources = {};
}

uint32_t VulkanComputeQueue::Find(rhi::SubmissionTicket ticket) const
{
    if (!m_context || !ticket.IsValid() || ticket.device != m_context->GetDeviceId() ||
        ticket.queue != rhi::QueueRole::Compute || ticket.serial > m_lastSubmission.completionTicket.serial)
        throw std::invalid_argument("Compute completion does not belong to this host queue");
    for (uint32_t i = 0; i < m_slots.size(); ++i)
        if (m_slots[i].ticket.serial == ticket.serial)
            return i;
    if (ticket.serial <= m_completed)
        return UINT32_MAX;
    throw std::invalid_argument("Unknown compute submission ticket");
}

void VulkanComputeQueue::Wait(rhi::SubmissionTicket ticket)
{
    if (!WaitFor(ticket, UINT64_MAX))
        throw std::runtime_error("Compute submission wait timed out");
}

bool VulkanComputeQueue::WaitFor(rhi::SubmissionTicket ticket, uint64_t timeoutNanoseconds)
{
    const auto index = Find(ticket);
    if (index == UINT32_MAX)
        return true;
    const auto begin = std::chrono::steady_clock::now();
    const auto status = vkWaitForFences(m_context->GetDevice(), 1, &m_slots[index].fence, VK_TRUE, timeoutNanoseconds);
    const auto end = std::chrono::steady_clock::now();
    RecordWait(std::chrono::duration<double, std::milli>(end - begin).count());
    if (status == VK_TIMEOUT)
        return false;
    if (status != VK_SUCCESS)
        throw std::runtime_error("Compute submission wait failed");
    Complete(index);
    Collect();
    return true;
}

bool VulkanComputeQueue::IsComplete(rhi::SubmissionTicket ticket)
{
    const auto index = Find(ticket);
    if (index == UINT32_MAX)
        return true;
    const auto status = vkGetFenceStatus(m_context->GetDevice(), m_slots[index].fence);
    if (status == VK_NOT_READY)
        return false;
    if (status != VK_SUCCESS)
        throw std::runtime_error("Compute fence query failed");
    Complete(index);
    return true;
}

void VulkanComputeQueue::Collect()
{
    if (!m_context)
        return;
    for (uint32_t i = 0; i < m_slots.size(); ++i) {
        if (!m_slots[i].ticket.IsValid())
            continue;
        const auto status = vkGetFenceStatus(m_context->GetDevice(), m_slots[i].fence);
        if (status == VK_SUCCESS)
            Complete(i);
        else if (status != VK_NOT_READY)
            throw std::runtime_error("Compute fence query failed");
    }
    // The engine's central retirement pass consumes the completed epoch.
}

bool VulkanComputeQueue::SetProfilingEnabled(bool enabled)
{
    if (!m_context)
        throw std::logic_error("Compute profiling requires an initialized host");
    if (enabled == static_cast<bool>(m_timestamps))
        return true;
    for (auto &slot : m_slots)
        if (slot.ticket.IsValid())
            Wait(slot.ticket);
    if (!enabled) {
        m_timestamps.reset();
        return true;
    }
    auto queries = std::make_unique<GpuTimestampQueries>();
    if (!queries->Initialize(*m_context, static_cast<uint32_t>(m_slots.size()), 1,
                             m_queues->GetSnapshot(rhi::QueueRole::Compute).family))
        return false;
    m_timestamps = std::move(queries);
    return true;
}

uint64_t VulkanComputeQueue::GetPendingSubmissionCount() const noexcept
{
    return static_cast<uint64_t>(
        std::count_if(m_slots.begin(), m_slots.end(), [](const Slot &slot) { return slot.ticket.IsValid(); }));
}

rhi::SubmissionTicket VulkanComputeQueue::GetCapacityPredecessor() const noexcept
{
    if (!m_context || m_slots.empty() || FindFreeSlot() != UINT32_MAX)
        return {};
    return m_slots[m_next].ticket; // Same accepted slot as blocking Submit.
}

rhi::SubmissionTicket VulkanComputeQueue::Submit(const Recorder &record, rhi::ComputeSubmissionResources resources)
{
    if (!m_context || !record)
        throw std::invalid_argument("Compute submission requires an initialized host and recorder");
    Collect();
    auto index = FindFreeSlot();
    if (index == UINT32_MAX) {
        index = m_next;
        Wait(m_slots[index].ticket);
    }
    return *SubmitToSlot(index, record, std::move(resources), false, {});
}

std::optional<rhi::SubmissionTicket> VulkanComputeQueue::TrySubmit(const Recorder &record,
                                                                   const rhi::ComputeSubmissionResources &resources,
                                                                   const Admission &admit)
{
    if (!m_context || !record)
        throw std::invalid_argument("Compute submission requires an initialized host and recorder");
    Collect();
    const auto index = FindFreeSlot();
    if (index == UINT32_MAX)
        return std::nullopt;
    return SubmitToSlot(index, record, resources, true, admit);
}

uint32_t VulkanComputeQueue::FindFreeSlot() const noexcept
{
    const auto count = static_cast<uint32_t>(m_slots.size());
    for (uint32_t distance = 0; distance < count; ++distance) {
        const auto index = (m_next + distance) % count;
        if (!m_slots[index].ticket.IsValid())
            return index;
    }
    return UINT32_MAX;
}

std::optional<rhi::SubmissionTicket> VulkanComputeQueue::SubmitToSlot(uint32_t index, const Recorder &record,
                                                                      rhi::ComputeSubmissionResources resources,
                                                                      bool managed, const Admission &admit)
{
    const auto submitBegin = std::chrono::steady_clock::now();
    auto &uploads = m_executor.CommandUploads(index, rhi::QueueRole::Compute);
    auto &slot = m_slots[index];
    struct PendingSubmission
    {
        VulkanCommandUploads &uploads;
        VulkanQueueManager &queues;
        Slot &slot;
        bool recording = false;
        bool submitted = false;
        ~PendingSubmission()
        {
            if (!recording)
                uploads.Discard();
            if (!submitted && slot.epoch != rhi::InvalidSubmissionSerial) {
                queues.CompleteCompletionEpoch(slot.epoch);
                slot.epoch = rhi::InvalidSubmissionSerial;
            }
        }
    } pending{uploads, *m_queues, slot};
    if ((managed || resources.uploadStagingBytes) && !uploads.Prepare(resources.uploadStagingBytes, managed)) {
        if (managed)
            return std::nullopt;
        throw std::runtime_error("Failed to allocate compute command upload storage");
    }
    if (admit && !admit())
        return std::nullopt;
    if (vkResetFences(m_context->GetDevice(), 1, &slot.fence) != VK_SUCCESS)
        throw std::runtime_error("Compute fence reset failed");
    slot.epoch = m_queues->ReserveCompletionEpoch();
    VulkanSubmissionExecutor::ExternalSync sync;
    sync.completionFence = slot.fence;
    sync.completionEpoch = slot.epoch;
    std::exception_ptr recordingError;
    const VulkanSubmissionExecutor::BatchRecorder recorder = [&](uint32_t, VkCommandBuffer commands) {
        rhi::TimestampRegionHandle region;
        if (m_timestamps) {
            m_timestamps->BeginFrame(commands, index, false);
            region = m_timestamps->BeginRegion(commands, "compute_submission", VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT);
        }
        RecordingContext context(*m_context, commands, *m_queues, sync, m_replayPool);
        bool recorded = false;
        try {
            recorded = record(context);
        } catch (...) {
            recordingError = std::current_exception();
        }
        if (m_timestamps) {
            m_timestamps->EndRegion(commands, region, VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT);
            m_timestamps->FinishFrame(commands, index);
        }
        return recorded;
    };
    pending.recording = true; // Execute now owns abandonment or retirement.
    const auto result = m_executor.Execute(index, m_plan, recorder, sync);
    pending.submitted = result.submittedBatchCount != 0;
    if (!result.Succeeded()) {
        if (recordingError)
            std::rethrow_exception(recordingError);
        throw std::runtime_error("Compute submission failed");
    }
    slot.ticket = result.completionTicket;
    slot.resources = std::move(resources);
    const auto submitEnd = std::chrono::steady_clock::now();
    RecordSubmission(std::chrono::duration<double, std::milli>(submitEnd - submitBegin).count());
    if (m_timestamps)
        m_timestamps->MarkSubmitted(index);
    m_lastSubmission = result;
    m_next = (index + 1) % static_cast<uint32_t>(m_slots.size());
    return slot.ticket;
}

} // namespace infernux::vk
