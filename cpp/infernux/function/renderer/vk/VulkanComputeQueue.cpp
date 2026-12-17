#include "VulkanComputeQueue.h"
#include "GpuPassTiming.h"
#include "RhiVulkanTypes.h"
#include "VkDeviceContext.h"
#include "VulkanQueueManager.h"
#include "VulkanRhiDevice.h"
#include <algorithm>
#include <chrono>
#include <exception>
#include <mutex>
#include <stdexcept>
#if defined(__ANDROID__)
// Temporary first-step CCD diagnostics; remove after the Android hang is resolved.
#include <SDL3/SDL_log.h>
#include <atomic>
#endif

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
#if defined(__ANDROID__)
std::atomic<uint64_t> androidCcdSubmitAttempts{0};
std::atomic<uint64_t> androidCcdFencePendingPolls{0};
std::atomic<uint64_t> androidCcdNoSlotPolls{0};

void TraceAndroidCcdFence(uint32_t slot, uint64_t serial, VkResult result)
{
    if (result == VK_NOT_READY) {
        const auto poll = androidCcdFencePendingPolls.fetch_add(1, std::memory_order_relaxed) + 1;
        // Exponential sampling bounds output even if the host polls continuously.
        if (poll > 4 && (poll & (poll - 1)) != 0)
            return;
        SDL_LogWarn(SDL_LOG_CATEGORY_APPLICATION, "InfernuxCCD fence_pending slot=%u serial=%llu poll=%llu", slot,
                    static_cast<unsigned long long>(serial), static_cast<unsigned long long>(poll));
    } else if (serial <= 16 || result != VK_SUCCESS) {
        SDL_LogWarn(SDL_LOG_CATEGORY_APPLICATION, "InfernuxCCD fence_result slot=%u serial=%llu result=%d", slot,
                    static_cast<unsigned long long>(serial), static_cast<int>(result));
    }
}
#endif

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
    struct KernelSink
    {
        VkQueryPool pool;
        std::vector<std::string> &names;
        uint32_t &count;
        uint32_t capacity;
    };

    RecordingContext(VkDeviceContext &device, VkCommandBuffer commands, VulkanQueueManager &queues,
                     VulkanSubmissionExecutor::ExternalSync &sync, std::shared_ptr<VulkanComputeReplayPool> &replay,
                     KernelSink *kernels = nullptr)
        : m_device(device), m_commands(commands), m_queues(queues), m_sync(sync), m_replay(replay), m_kernels(kernels)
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
    void TransitionTexture(const rhi::TextureAccessBarrier &transition) override
    {
        const VkImage image = m_device.GetRhiDevice().Resolve(transition.texture);
        if (image == VK_NULL_HANDLE)
            return;
        const auto toVkLayout = [](rhi::TextureLayout layout) noexcept -> VkImageLayout {
            switch (layout) {
            case rhi::TextureLayout::General:
                return VK_IMAGE_LAYOUT_GENERAL;
            case rhi::TextureLayout::ColorAttachment:
                return VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL;
            case rhi::TextureLayout::DepthStencilAttachment:
                return VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL;
            case rhi::TextureLayout::DepthStencilReadOnly:
                return VK_IMAGE_LAYOUT_DEPTH_STENCIL_READ_ONLY_OPTIMAL;
            case rhi::TextureLayout::ShaderReadOnly:
                return VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;
            case rhi::TextureLayout::TransferSource:
                return VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL;
            case rhi::TextureLayout::TransferDestination:
                return VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL;
            case rhi::TextureLayout::Present:
                return VK_IMAGE_LAYOUT_PRESENT_SRC_KHR;
            case rhi::TextureLayout::Automatic:
            case rhi::TextureLayout::Undefined:
            default:
                return VK_IMAGE_LAYOUT_UNDEFINED;
            }
        };
        VkImageMemoryBarrier barrier{VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER};
        barrier.srcAccessMask = rhi::ToVkAccessFlags(transition.srcAccess);
        barrier.dstAccessMask = rhi::ToVkAccessFlags(transition.dstAccess);
        barrier.oldLayout = toVkLayout(transition.oldLayout);
        barrier.newLayout = toVkLayout(transition.newLayout);
        barrier.srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
        barrier.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
        barrier.image = image;
        barrier.subresourceRange.aspectMask = transition.aspect == rhi::TextureAspect::Depth ? VK_IMAGE_ASPECT_DEPTH_BIT
                                              : transition.aspect == rhi::TextureAspect::Stencil
                                                  ? VK_IMAGE_ASPECT_STENCIL_BIT
                                              : transition.aspect == rhi::TextureAspect::DepthStencil
                                                  ? (VK_IMAGE_ASPECT_DEPTH_BIT | VK_IMAGE_ASPECT_STENCIL_BIT)
                                                  : VK_IMAGE_ASPECT_COLOR_BIT;
        barrier.subresourceRange.baseMipLevel = 0;
        barrier.subresourceRange.levelCount = (std::max)(1u, transition.mipLevels);
        barrier.subresourceRange.baseArrayLayer = 0;
        barrier.subresourceRange.layerCount = (std::max)(1u, transition.arrayLayers);
        vkCmdPipelineBarrier(m_commands,
                             rhi::ToVkPipelineStages(transition.srcStage, VK_PIPELINE_STAGE_ALL_COMMANDS_BIT),
                             rhi::ToVkPipelineStages(transition.dstStage, VK_PIPELINE_STAGE_ALL_COMMANDS_BIT), 0, 0,
                             nullptr, 0, nullptr, 1, &barrier);
    }
    bool SupportsComputeReplay() const noexcept override
    {
        // Timed submissions record every dispatch directly into the primary buffer.
        return m_kernels == nullptr;
    }
    void AfterDispatch(std::string_view name) override
    {
        if (!m_kernels || m_kernels->count >= m_kernels->capacity)
            return;
        vkCmdWriteTimestamp(m_commands, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, m_kernels->pool, m_kernels->count++);
        m_kernels->names.emplace_back(name);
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
    KernelSink *m_kernels;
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
        if (slot.ticket.IsValid()) {
            if (vkWaitForFences(m_context->GetDevice(), 1, &slot.fence, VK_TRUE, UINT64_MAX) == VK_SUCCESS)
                Complete(i);
            else if (slot.resources.receipt)
                slot.resources.receipt->Resolve(false);
        }
        if (slot.fence != VK_NULL_HANDLE)
            vkDestroyFence(m_context->GetDevice(), slot.fence, nullptr);
    }
    m_timestamps.reset();
    DestroyKernelTimestamps();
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
#if defined(__ANDROID__)
    const auto traceSerial = slot.ticket.serial;
    if (traceSerial <= 16)
        SDL_LogWarn(SDL_LOG_CATEGORY_APPLICATION, "InfernuxCCD complete_begin slot=%u serial=%llu", index,
                    static_cast<unsigned long long>(traceSerial));
#endif
    const auto timing = m_timestamps ? m_timestamps->CollectCompletedFrame(index) : std::nullopt;
    if (timing)
        gpu_pass_timing::AccumulateFrameTrace(*timing, m_timestamps->Capabilities(), m_context->GetDevice(), slot.epoch,
                                              slot.ticket.serial);
    CollectKernelTimestamps(slot);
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
        slot.resources.receipt->Resolve(true);
    slot.resources = {};
#if defined(__ANDROID__)
    if (traceSerial <= 16)
        SDL_LogWarn(SDL_LOG_CATEGORY_APPLICATION, "InfernuxCCD complete_end slot=%u serial=%llu", index,
                    static_cast<unsigned long long>(traceSerial));
#endif
}

void VulkanComputeQueue::CheckWaitResult(VkResult status, const char *error)
{
    if (status == VK_SUCCESS)
        return;
    if (status == VK_ERROR_DEVICE_LOST) {
        for (const auto &slot : m_slots)
            if (slot.resources.receipt)
                slot.resources.receipt->Resolve(false);
        throw std::runtime_error("Vulkan compute device lost");
    }
    throw std::runtime_error(error);
}

void VulkanComputeQueue::CollectKernelTimestamps(Slot &slot)
{
    auto &timed = slot.kernels;
    if (timed.count < 2)
        return;
    std::vector<uint64_t> values(timed.count);
    if (vkGetQueryPoolResults(m_context->GetDevice(), timed.pool, 0, timed.count, values.size() * sizeof(uint64_t),
                              values.data(), sizeof(uint64_t), VK_QUERY_RESULT_64_BIT) == VK_SUCCESS) {
        const double period = m_context->GetDeviceProperties().limits.timestampPeriod * 1.0e-6;
        for (uint32_t i = 1; i < timed.count; ++i)
            gpu_pass_timing::AccumulateComputeKernel(timed.names[i - 1],
                                                     static_cast<double>(values[i] - values[i - 1]) * period);
    }
    timed.count = 0;
    timed.names.clear();
}

void VulkanComputeQueue::DestroyKernelTimestamps() noexcept
{
    for (auto &slot : m_slots)
        if (slot.kernels.pool != VK_NULL_HANDLE) {
            vkDestroyQueryPool(m_context->GetDevice(), slot.kernels.pool, nullptr);
            slot.kernels.pool = VK_NULL_HANDLE;
        }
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
    CheckWaitResult(status, "Compute submission wait failed");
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
#if defined(__ANDROID__)
    TraceAndroidCcdFence(index, ticket.serial, status);
#endif
    if (status == VK_NOT_READY)
        return false;
    CheckWaitResult(status, "Compute fence query failed");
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
#if defined(__ANDROID__)
        TraceAndroidCcdFence(i, m_slots[i].ticket.serial, status);
#endif
        if (status == VK_SUCCESS)
            Complete(i);
        else if (status != VK_NOT_READY)
            CheckWaitResult(status, "Compute fence query failed");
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
    if (index == UINT32_MAX) {
#if defined(__ANDROID__)
        const auto poll = androidCcdNoSlotPolls.fetch_add(1, std::memory_order_relaxed) + 1;
        if (poll <= 4 || (poll & (poll - 1)) == 0)
            SDL_LogWarn(SDL_LOG_CATEGORY_APPLICATION, "InfernuxCCD submit_no_slot poll=%llu slots=%u",
                        static_cast<unsigned long long>(poll), static_cast<unsigned int>(m_slots.size()));
#endif
        return std::nullopt;
    }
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
#if defined(__ANDROID__)
    const auto traceAttempt = androidCcdSubmitAttempts.fetch_add(1, std::memory_order_relaxed) + 1;
    const bool traceSubmit = traceAttempt <= 16;
    if (traceSubmit)
        SDL_LogWarn(SDL_LOG_CATEGORY_APPLICATION,
                    "InfernuxCCD submit_prepare_begin attempt=%llu slot=%u bytes=%llu managed=%d",
                    static_cast<unsigned long long>(traceAttempt), index,
                    static_cast<unsigned long long>(resources.uploadStagingBytes), static_cast<int>(managed));
#endif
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
#if defined(__ANDROID__)
        if (traceSubmit)
            SDL_LogWarn(SDL_LOG_CATEGORY_APPLICATION, "InfernuxCCD submit_upload_refused attempt=%llu slot=%u",
                        static_cast<unsigned long long>(traceAttempt), index);
#endif
        if (managed)
            return std::nullopt;
        throw std::runtime_error("Failed to allocate compute command upload storage");
    }
    if (admit && !admit()) {
#if defined(__ANDROID__)
        if (traceSubmit)
            SDL_LogWarn(SDL_LOG_CATEGORY_APPLICATION, "InfernuxCCD submit_readback_refused attempt=%llu slot=%u",
                        static_cast<unsigned long long>(traceAttempt), index);
#endif
        return std::nullopt;
    }
    if (vkResetFences(m_context->GetDevice(), 1, &slot.fence) != VK_SUCCESS)
        throw std::runtime_error("Compute fence reset failed");
    slot.epoch = m_queues->ReserveCompletionEpoch();
    VulkanSubmissionExecutor::ExternalSync sync;
    sync.completionFence = slot.fence;
    sync.completionEpoch = slot.epoch;
    std::exception_ptr recordingError;
    const VulkanSubmissionExecutor::BatchRecorder recorder = [&](uint32_t, VkCommandBuffer commands) {
#if defined(__ANDROID__)
        if (traceSubmit)
            SDL_LogWarn(SDL_LOG_CATEGORY_APPLICATION, "InfernuxCCD record_begin attempt=%llu slot=%u",
                        static_cast<unsigned long long>(traceAttempt), index);
#endif
        rhi::TimestampRegionHandle region;
        if (m_timestamps) {
            m_timestamps->BeginFrame(commands, index, false);
            region = m_timestamps->BeginRegion(commands, "compute_submission", VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT);
        }
        std::optional<RecordingContext::KernelSink> kernels;
        auto &timed = slot.kernels;
        timed.count = 0;
        timed.names.clear();
        if (gpu_pass_timing::ComputeKernelsEnabled()) {
            if (timed.pool == VK_NULL_HANDLE) {
                VkQueryPoolCreateInfo info{VK_STRUCTURE_TYPE_QUERY_POOL_CREATE_INFO};
                info.queryType = VK_QUERY_TYPE_TIMESTAMP;
                info.queryCount = KernelTimestamps::Capacity + 1;
                if (vkCreateQueryPool(m_context->GetDevice(), &info, nullptr, &timed.pool) != VK_SUCCESS)
                    throw std::runtime_error("Failed to create compute kernel timestamp pool");
            }
            vkCmdResetQueryPool(commands, timed.pool, 0, KernelTimestamps::Capacity + 1);
            // Query zero is the start of the first dispatch; each later query ends one dispatch.
            vkCmdWriteTimestamp(commands, VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT, timed.pool, 0);
            timed.count = 1;
            kernels.emplace(
                RecordingContext::KernelSink{timed.pool, timed.names, timed.count, KernelTimestamps::Capacity + 1});
        }
        RecordingContext context(*m_context, commands, *m_queues, sync, m_replayPool, kernels ? &*kernels : nullptr);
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
#if defined(__ANDROID__)
        if (traceSubmit)
            SDL_LogWarn(SDL_LOG_CATEGORY_APPLICATION,
                        "InfernuxCCD record_end attempt=%llu slot=%u recorded=%d exception=%d",
                        static_cast<unsigned long long>(traceAttempt), index, static_cast<int>(recorded),
                        static_cast<int>(static_cast<bool>(recordingError)));
#endif
        return recorded;
    };
    pending.recording = true; // Execute now owns abandonment or retirement.
#if defined(__ANDROID__)
    if (traceSubmit)
        SDL_LogWarn(SDL_LOG_CATEGORY_APPLICATION, "InfernuxCCD execute_begin attempt=%llu slot=%u epoch=%llu",
                    static_cast<unsigned long long>(traceAttempt), index, static_cast<unsigned long long>(slot.epoch));
#endif
    const auto result = m_executor.Execute(index, m_plan, recorder, sync);
#if defined(__ANDROID__)
    if (traceSubmit || !result.Succeeded())
        SDL_LogWarn(
            SDL_LOG_CATEGORY_APPLICATION,
            "InfernuxCCD execute_end attempt=%llu slot=%u result=%d accepted_batches=%zu serial=%llu elapsed_ms=%.3f",
            static_cast<unsigned long long>(traceAttempt), index, static_cast<int>(result.result),
            result.submittedBatchCount, static_cast<unsigned long long>(result.completionTicket.serial),
            std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - submitBegin).count());
#endif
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
