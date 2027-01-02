/**
 * @file VkCoreDraw.cpp
 * @brief InxVkCoreModular — Vulkan frame and scene draw recording
 *
 * Split from InxVkCoreModular.cpp for maintainability.
 */

#include "InxError.h"
#include "InxVkCoreModular.h"
#if defined(_MSC_VER)
#include <intrin.h>
#elif defined(__x86_64__) || defined(__i386__)
#include <immintrin.h>
#endif
#include "MeshVertexLayout.h"
#include "ProfileConfig.h"
#include "RendererSelection.h"
#include "SceneDrawRouting.h"
#include "SceneRenderGraph.h"
#include "VkSceneMeshVisibility.h"
#include "vk/DescriptorBindTrace.h"
#include "vk/GpuPassTiming.h"
#include "vk/RenderStatisticsScope.h"
#include "vk/RhiVulkanTypes.h"
#include "vk/VkRenderUtils.h"
#include "vk/VkTypes.h"
#include <function/resources/ShaderAsset/ShaderAsset.h>

#include <core/threading/FrameWorkOwner.h>
#include <function/renderer/Frustum.h>
#include <function/renderer/shader/ShaderViewBindings.h>
#include <function/renderer/vk/runtime/shader/ShaderProgram.h>
#include <function/resources/AssetRegistry/AssetRegistry.h>
#include <function/resources/InxMaterial/InxMaterial.h>
#include <function/resources/InxMesh/InxMesh.h>
#include <function/scene/LightingData.h>

#include <SDL3/SDL.h>
#include <glm/glm.hpp>
#include <glm/gtc/matrix_transform.hpp>

#include <algorithm>
#include <array>
#include <chrono>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <stdexcept>
#include <unordered_map>
#include <unordered_set>
#include <vector>

namespace infernux
{

// ============================================================================
// Rendering
// ============================================================================

void InxVkCoreModular::WaitForPresentation()
{
    if (m_presentJob.IsValid())
        JobSystem::Get().WaitPassiveCompletion(m_presentJob);
}

void InxVkCoreModular::WaitForPresentationDisplay(uint64_t timeoutNanoseconds)
{
    WaitForPresentation();
    if (!m_backend.Presentation().IsValid())
        return;
    const auto slot = m_backend.Presentation().WaitForDisplaySlot(timeoutNanoseconds);
    if (slot == vk::SwapchainResult::NeedRecreate)
        m_framebufferResized = true;
    else if (slot == vk::SwapchainResult::SurfaceLost)
        m_presentationSurfaceLost = true;
}

void InxVkCoreModular::ApplyPresentationResult(const QueuedPresentation &presentation)
{
    static const bool auditPresent = SDL_getenv("INFERNUX_PRESENT_AUDIT") != nullptr;
    const auto start = auditPresent ? std::chrono::steady_clock::now() : std::chrono::steady_clock::time_point{};
    switch (presentation.result) {
    case vk::SwapchainResult::Success:
        if (m_firstVisiblePresentationPending) {
            m_firstVisiblePresentationPending = false;
            m_firstVisiblePresentationCompleted = true;
            SDL_Log("INFERNUX_FIRST_REVEAL_PRESENT");
        }
        m_backend.Device().GetRhiDevice().CheckpointPipelineCache();
        break;
    case vk::SwapchainResult::SurfaceLost:
        m_presentationSurfaceLost = true;
        INXLOG_WARN("Platform presentation surface was lost while presenting; scheduling a surface rebind");
        break;
    case vk::SwapchainResult::NeedRecreate:
        m_framebufferResized = true;
        break;
    default:
        throw std::runtime_error("Failed to present the submitted frame");
    }
    if (auditPresent)
        SDL_Log("INFERNUX_PRESENT_RESULT accepted_ns=%llu apply_ns=%lld",
                static_cast<unsigned long long>(presentation.acceptedNs),
                static_cast<long long>(
                    std::chrono::duration_cast<std::chrono::nanoseconds>(std::chrono::steady_clock::now() - start)
                        .count()));
}

rhi::PresentationTimingReceipt InxVkCoreModular::DrawFrame(rhi::PresentationWindowOutput output,
                                                           std::array<double, 6> *phaseTimings,
                                                           rhi::PresentationSchedule schedule)
{
    WindowOutput vkOutput = WindowOutput::Display;
    switch (output) {
    case rhi::PresentationWindowOutput::Disabled:
        vkOutput = WindowOutput::Disabled;
        break;
    case rhi::PresentationWindowOutput::Display:
        vkOutput = WindowOutput::Display;
        break;
    case rhi::PresentationWindowOutput::DisplayAndCapture:
        vkOutput = WindowOutput::DisplayAndCapture;
        break;
    }
    return DrawFrame(vkOutput, phaseTimings, schedule);
}

InxVkCoreModular::PresentationTiming InxVkCoreModular::PollQueuedPresentation()
{
    if (!m_presentJob.IsValid() || !m_presentJob.IsComplete())
        return {};
    m_presentJob = {};
    ApplyPresentationResult(m_queuedPresentation);
    return {m_queuedPresentation.acceptedNs};
}

InxVkCoreModular::PresentationTiming InxVkCoreModular::DrawFrame(WindowOutput output,
                                                                 std::array<double, 6> *phaseTimings,
                                                                 rhi::PresentationSchedule schedule)
try {
    struct DrawBufferBindingsScope
    {
        InxVkCoreModular &core;
        ~DrawBufferBindingsScope()
        {
            core.SetDrawBufferBindings(nullptr);
        }
    } drawBufferBindingsScope{*this};
    if (m_frameFailure)
        std::rethrow_exception(m_frameFailure);
    auto phaseStart = phaseTimings ? std::chrono::steady_clock::now() : std::chrono::steady_clock::time_point{};
    if (phaseTimings)
        phaseTimings->fill(0.0);
#if INFERNUX_FRAME_PROFILE
    using Clock = std::chrono::high_resolution_clock;
    auto _t0 = Clock::now();
    auto _tPrev = _t0;
    auto _tNow = _t0;
#endif

    const uint32_t frameSlot = GetCurrentFrameSlot();
    auto &presentation = m_backend.Presentation();
    const VkExtent2D extent = presentation.GetExtent();
    uint32_t imageIndex = 0;
    bool presenting = false;
    if (output != WindowOutput::Disabled && extent.width && extent.height) {
        const auto result = presentation.AcquireNextImage(frameSlot, imageIndex);
        switch (result) {
        case vk::SwapchainResult::Success:
            presenting = true;
            break;
        case vk::SwapchainResult::SkipFrame:
            break;
        case vk::SwapchainResult::NeedRecreate:
            m_framebufferResized = true;
            break;
        case vk::SwapchainResult::SurfaceLost:
            m_presentationSurfaceLost = true;
            INXLOG_WARN("Platform presentation surface was lost while acquiring an image; scheduling a surface rebind");
            break;
        case vk::SwapchainResult::Error:
            throw std::runtime_error("Failed to acquire swapchain image");
        }
    }
    if (phaseTimings) {
        const auto now = std::chrono::steady_clock::now();
        (*phaseTimings)[0] = std::chrono::duration<double, std::milli>(now - phaseStart).count();
        phaseStart = now;
    }
#if INFERNUX_FRAME_PROFILE
    _tNow = Clock::now();
    m_drawSubMs[0] += std::chrono::duration<double, std::milli>(_tNow - _tPrev).count();
    _tPrev = _tNow;
#endif

    rhi::SubmissionPlan submissionPlan;
    std::string submissionPlanError;
    const auto graphicsQueue = m_backend.Queues().GetSnapshot(rhi::QueueRole::Graphics);
    const auto computeQueue = m_backend.Queues().GetSnapshot(rhi::QueueRole::Compute);
    const bool independentCompute = graphicsQueue.queue != VK_NULL_HANDLE && computeQueue.queue != VK_NULL_HANDLE &&
                                    graphicsQueue.nativeLane != UINT32_MAX && computeQueue.nativeLane != UINT32_MAX &&
                                    graphicsQueue.nativeLane != computeQueue.nativeLane;
    const bool partitionedCompute = independentCompute && m_frameAsyncSimulationExecutor &&
                                    m_frameAsyncExportExecutor && m_framePartitionedComputeReady &&
                                    m_framePartitionedComputeReady();
    const bool asyncCompute =
        partitionedCompute && m_frameAsyncComputeReady && m_frameAsyncComputeGeneration && m_frameAsyncComputeReady();
    if (!asyncCompute) {
        // Losing async readiness is a lifecycle boundary (Play/Stop, reset,
        // graph removal, or a temporarily empty scheduler). The next async
        // frame must prime exported state again. Keep the last timeline: it is
        // cheap once signaled and is the only exact dependency on old resident
        // particle resources when readiness returns.
        m_frameAsyncComputePrimed = false;
        m_frameAsyncComputePrimedGeneration = 0;
    }
    const uint64_t asyncComputeGeneration = asyncCompute ? m_frameAsyncComputeGeneration() : 0;
    const bool primeAsyncCompute =
        asyncCompute && (!m_frameAsyncComputePrimed || asyncComputeGeneration != m_frameAsyncComputePrimedGeneration);
    const bool frameComputeHasWork =
        m_frameComputeExecutor && (!m_frameComputeWorkPredicate || m_frameComputeWorkPredicate());
    const bool separateComputeBatch = !asyncCompute && frameComputeHasWork && partitionedCompute;

    m_frameBufferReadDependencies.clear();
    m_frameResidentVertexReads.clear();
    RetirePoseBindings();
    m_frameSubmission.Reset();
    m_frameSubmission.SetPreviousQueueCompletions(m_previousFrameQueueCompletions);
    const rhi::DeviceId device = m_backend.Device().GetDeviceId();
    PrepareWorldRayMaterialPages(m_frameSubmission);
    std::vector<uint32_t> frameDependencies;
    if (m_framePreSetupBuilder &&
        !m_framePreSetupBuilder(m_frameSubmission, frameDependencies, asyncCompute || frameComputeHasWork)) {
        throw std::runtime_error("Failed to publish pre-setup queue ownership releases");
    }

    uint32_t particleComputeWork = 0;
    if (primeAsyncCompute || separateComputeBatch) {
        // OwnershipRelease must be submitted before PrimeSimulation waits
        // on it. The previous order queued compute first; when Scene/Game
        // views were hidden that frame, the release never existed and the
        // compute acquire sat on exclusive Graphics-owned buffers.
        const uint32_t primeSimulation = m_frameSubmission.AddWork(
            device, rhi::QueueRole::Compute, rhi::SubmissionDomain::Frame, rhi::InvalidRenderViewId,
            rhi::PipelineStage::ComputeShader, frameDependencies,
            [this]([[maybe_unused]] VkCommandBuffer commandBuffer) {
                return m_frameAsyncSimulationExecutor(commandBuffer);
            },
            "GpuParticle/PrimeSimulation");
        particleComputeWork = m_frameSubmission.AddWork(
            device, rhi::QueueRole::Compute, rhi::SubmissionDomain::Frame, rhi::InvalidRenderViewId,
            rhi::PipelineStage::ComputeShader, {primeSimulation},
            [this](VkCommandBuffer commandBuffer) { return m_frameAsyncExportExecutor(commandBuffer); },
            "GpuParticle/PrimeExport");
        // Play -> Stop -> Play often has preroll, so CanExecuteAsync is
        // false and the old path recorded the entire particle graph into
        // one GpuParticle/Simulation buffer. That erased the compiled
        // sim/export boundary and tripped the 1000 ms frame watchdog.
        // Keep the same two-submission split as async prime.
    } else if (!asyncCompute && frameComputeHasWork) {
        // Small particle workloads stay on Graphics. This is not a CPU
        // fallback: the same GPU compute graph is recorded before the
        // camera graphs, but queue order replaces the expensive
        // previous-frame fence/timeline dependency. It also keeps all
        // particle buffers on one queue family, preserving the validation
        // guarantees that motivated the cross-frame guard.
        particleComputeWork = m_frameSubmission.AddWork(
            device, rhi::QueueRole::Graphics, rhi::SubmissionDomain::Frame, rhi::InvalidRenderViewId,
            rhi::PipelineStage::ComputeShader, frameDependencies,
            [this](VkCommandBuffer commandBuffer) {
                m_frameComputeExecutor(commandBuffer);
                return true;
            },
            "GpuParticle/InlineSimulation");
    }

    const bool gpuTiming = INFERNUX_FRAME_PROFILE != 0 || vk::gpu_pass_timing::Enabled();

    std::vector<uint32_t> presentationDependencies = frameDependencies;
    if (m_frameSubmissionBuilder && !m_frameSubmissionBuilder(m_frameSubmission, frameDependencies, particleComputeWork,
                                                              presentationDependencies)) {
        throw std::runtime_error("Failed to compose frame RenderGraph submissions");
    }

    uint32_t simulationWork = 0;
    if (asyncCompute && !primeAsyncCompute) {
        // RenderGraphs consume the previous exported generation. Queueing
        // next-frame simulation after their view-local compute batches
        // lets simulation overlap the current Graphics lane.
        simulationWork = m_frameSubmission.AddWork(
            device, rhi::QueueRole::Compute, rhi::SubmissionDomain::Frame, rhi::InvalidRenderViewId,
            rhi::PipelineStage::ComputeShader, {},
            [this](VkCommandBuffer commandBuffer) { return m_frameAsyncSimulationExecutor(commandBuffer); },
            "GpuParticle/AsyncSimulation");
    }

    // Without a window image, skip empty plans while keeping any admitted
    // view, particle, initialization or capture work on the same frame slot.
    if (!presenting && m_frameSubmission.WorkCount() == 0)
        return {};

    const auto finishTimings = [this, gpuTiming](VkCommandBuffer commandBuffer) {
        if (!gpuTiming)
            return true;
        EndGpuProfileRegion(commandBuffer, m_frameTimestampRegion);
        m_frameTimestampRegion = {};
        m_gpuTimestampQueries.FinishFrame(commandBuffer, m_currentFrame);
        return true;
    };
    uint32_t presentationWork = 0;
    const bool captureWindow = output == WindowOutput::DisplayAndCapture;
    if (presenting) {
        presentationWork = m_frameSubmission.AddWork(
            device, rhi::QueueRole::Graphics, rhi::SubmissionDomain::Frame, m_presentationView.id,
            rhi::PipelineStage::ColorOutput, presentationDependencies,
            [this, imageIndex, finishTimings, captureWindow, gpuTiming](VkCommandBuffer commandBuffer) {
                const auto composition =
                    gpuTiming ? BeginGpuProfileRegion(commandBuffer, "Frame/Present") : rhi::TimestampRegionHandle{};
                RecordGuiPresentation(commandBuffer, imageIndex);
                if (gpuTiming)
                    EndGpuProfileRegion(commandBuffer, composition);
                return finishTimings(commandBuffer) &&
                       (!captureWindow || RecordPresentationReadback(commandBuffer, imageIndex));
            },
            "Frame/Present");
    } else if (gpuTiming) {
        (void)m_frameSubmission.AddWork(device, rhi::QueueRole::Graphics, rhi::SubmissionDomain::Frame,
                                        rhi::InvalidRenderViewId, rhi::PipelineStage::AllGraphics,
                                        presentationDependencies, finishTimings, "Frame/Finalize");
    }

    if (asyncCompute && !primeAsyncCompute) {
        std::vector<uint32_t> exportDependencies{simulationWork};
        const uint32_t finalGraphics = m_frameSubmission.LastWork(rhi::QueueRole::Graphics);
        if (finalGraphics != 0)
            exportDependencies.push_back(finalGraphics);
        (void)m_frameSubmission.AddWork(
            device, rhi::QueueRole::Compute, rhi::SubmissionDomain::Frame, rhi::InvalidRenderViewId,
            rhi::PipelineStage::ComputeShader, std::move(exportDependencies),
            [this](VkCommandBuffer commandBuffer) { return m_frameAsyncExportExecutor(commandBuffer); },
            "GpuParticle/AsyncExport");
    }

    if (!m_frameSubmission.Build(submissionPlan, submissionPlanError)) {
        throw std::runtime_error("Failed to build frame submission plan: " + submissionPlanError);
    }
    {
        const rhi::SubmissionPlanStatistics statistics = rhi::AnalyzeSubmissionPlan(submissionPlan);
        auto &telemetry = m_frameSubmissionTelemetry;
        ++telemetry.generation;
        telemetry.computeQueueIndependent = independentCompute;
        const auto transferQueue = m_backend.Queues().GetSnapshot(rhi::QueueRole::Transfer);
        telemetry.transferQueueIndependent =
            graphicsQueue.queue != VK_NULL_HANDLE && transferQueue.queue != VK_NULL_HANDLE &&
            graphicsQueue.nativeLane != UINT32_MAX && transferQueue.nativeLane != UINT32_MAX &&
            graphicsQueue.nativeLane != transferQueue.nativeLane;
        telemetry.asyncComputeActive = asyncCompute;
        telemetry.batchCount = statistics.batchCount;
        telemetry.graphicsBatchCount = statistics.graphicsBatchCount;
        telemetry.computeBatchCount = statistics.computeBatchCount;
        telemetry.transferBatchCount = statistics.transferBatchCount;
        telemetry.crossQueueDependencyCount = statistics.crossQueueDependencyCount;
        telemetry.unorderedComputeGraphicsPairCount = statistics.unorderedComputeGraphicsPairCount;
        telemetry.parallelComputeGraphics = independentCompute && statistics.unorderedComputeGraphicsPairCount != 0;
    }
    vk::VulkanSubmissionExecutor::ExternalSync externalSync{};
    externalSync.publishedBatches = m_frameSubmission.PublishedBatches(submissionPlan);
    if (!m_backend.Queues().ResetGraphicsFrameFence(frameSlot)) {
        throw std::runtime_error("Failed to reset graphics frame fence for slot " + std::to_string(frameSlot));
    }

    std::array<double, 3> executionTimings{};
    externalSync.cpuTimings = phaseTimings ? &executionTimings : nullptr;
    if (presenting) {
        externalSync.presentationWork = presentationWork;
        externalSync.imageAvailable = presentation.GetImageAvailableSemaphore(frameSlot);
        externalSync.renderFinished = presentation.GetRenderFinishedSemaphore(imageIndex);
    }
    m_frameSubmissionTelemetry.latestBackgroundComputeSerial =
        m_backend.Compute().LastSubmission().completionTicket.serial;
    m_frameSubmissionTelemetry.residentComputeWriteSerial = 0;
    m_frameSubmissionTelemetry.residentComputeWaitPending = false;
    struct ResidentReadScope
    {
        VkPipelineStageFlags source = 0;
        VkPipelineStageFlags destination = 0;
    };
    std::array<ResidentReadScope, static_cast<size_t>(rhi::QueueRole::Count)> residentReadScopes{};
    for (const auto &read : m_frameBufferReadDependencies) {
        const auto point = m_backend.Queues().DependencyFor(read.producer, read.consumer);
        if (point.semaphore != VK_NULL_HANDLE)
            externalSync.producers.push_back(
                {point.semaphore, point.value, rhi::ToVkPipelineStages(read.stages), read.consumer});
        else {
            auto &scope = residentReadScopes[static_cast<size_t>(read.consumer)];
            scope.source |= vk::ProducerWriteStages(read.producer.queue);
            scope.destination |= rhi::ToVkPipelineStages(read.stages);
        }
        // Compute-only diagnostics are not a device-wide resource version.
        if (read.producer.queue == rhi::QueueRole::Compute) {
            m_frameSubmissionTelemetry.residentComputeWriteSerial =
                (std::max)(m_frameSubmissionTelemetry.residentComputeWriteSerial, read.producer.serial);
            m_frameSubmissionTelemetry.residentComputeWaitPending |= point.pending;
        }
    }
    externalSync.completionFence = m_backend.Queues().GetGraphicsFrameFence(frameSlot);
    externalSync.completionEpoch = m_backend.Queues().GetFrameCompletionEpoch(frameSlot);
    if (m_previousFrameCompletion.IsValid() &&
        (primeAsyncCompute || separateComputeBatch ||
         (!asyncCompute && m_previousFrameCompletion.queue != rhi::QueueRole::Graphics))) {
        // Generation changes and inline simulation can touch old raw particle
        // storage before a view graph records. Keep their lifecycle backstop.
        // Steady async views instead require this accepted producer at each
        // actual cross-lane resource consumer in VulkanFrameSubmission.
        externalSync.previousFrameTimeline = m_backend.Queues().GetDependencyTimeline(m_previousFrameCompletion.queue);
        externalSync.previousFrameTimelineValue = m_previousFrameCompletion.serial;
        externalSync.previousFrameStages = VK_PIPELINE_STAGE_ALL_COMMANDS_BIT;
        externalSync.previousFrameWaitAtFirstBatch = primeAsyncCompute || separateComputeBatch;
    }

    vk::VulkanSubmissionExecutor::ExecuteResult executeResult{};
    bool timingStarted = false;
    try {
        m_backend.Queues().ReserveWorkCompletions(m_frameSubmission.WorkPublicationCount());
        executeResult = m_submissionExecutor.Execute(
            frameSlot, submissionPlan,
            [this, &submissionPlan, &residentReadScopes, gpuTiming, &timingStarted](uint32_t batchIndex,
                                                                                    VkCommandBuffer commandBuffer) {
                if (batchIndex >= submissionPlan.batches.size())
                    return false;
                const auto &batch = submissionPlan.batches[batchIndex];
                const auto queue = batch.queue;
                // Graphics regions use a graphics-owned query pool. Record the reset in
                // the first real batch so profiling does not become a dependency of other lanes.
                if (gpuTiming && !timingStarted && queue == rhi::QueueRole::Graphics) {
                    m_gpuTimestampQueries.BeginFrame(commandBuffer, m_currentFrame);
                    m_frameTimestampRegion = BeginGpuProfileRegion(commandBuffer, "Frame");
                    timingStarted = true;
                }
                // A view-batch region includes graph setup and barriers outside pass regions.
                const bool timeView = gpuTiming && queue == rhi::QueueRole::Graphics &&
                                      batch.view != rhi::InvalidRenderViewId && batch.view != m_presentationView.id;
                rhi::TimestampRegionHandle region{};
                if (timeView) {
                    auto name = "GraphBatch/V" + std::to_string(batch.view) + "/";
                    if (batch.diagnosticName.empty())
                        name += std::to_string(batchIndex);
                    else
                        name.append(batch.diagnosticName, 0, batch.diagnosticName.find('|'));
                    region = BeginGpuProfileRegion(commandBuffer, name);
                }
                auto &readScope = residentReadScopes[static_cast<size_t>(queue)];
                if (readScope.destination) {
                    // Same native lane: explicit memory visibility is still
                    // needed for compute, indirect and transfer consumers too.
                    VkMemoryBarrier barrier{VK_STRUCTURE_TYPE_MEMORY_BARRIER};
                    barrier.srcAccessMask = VK_ACCESS_MEMORY_WRITE_BIT;
                    barrier.dstAccessMask = VK_ACCESS_MEMORY_READ_BIT;
                    vkCmdPipelineBarrier(commandBuffer, readScope.source, readScope.destination, 0, 1, &barrier, 0,
                                         nullptr, 0, nullptr);
                    readScope = {};
                }
                const bool recorded = m_frameSubmission.RecordBatch(submissionPlan, batchIndex, commandBuffer);
                if (timeView)
                    EndGpuProfileRegion(commandBuffer, region);
                return recorded;
            },
            externalSync);
        if (phaseTimings)
            std::copy(executionTimings.begin(), executionTimings.end(), phaseTimings->begin() + 3);
    } catch (...) {
        m_resourceManager.CancelFrameImageReadbacks(externalSync.completionEpoch);
        if (m_frameComputeSubmissionCallback)
            m_frameComputeSubmissionCallback(false);
        if (!m_backend.Queues().AbandonGraphicsFrameSlot(frameSlot))
            INXLOG_ERROR("Failed to restore graphics frame slot after command recording exception");
        throw;
    }
    m_frameSubmissionTelemetry.residentComputeWriteSerial =
        (std::max)(m_frameSubmissionTelemetry.residentComputeWriteSerial,
                   executeResult.residentProducers.computeSerial);
    m_frameSubmissionTelemetry.residentComputeWaitPending |= executeResult.residentProducers.computeWaitPending;
    if (presentationWork && captureWindow && m_presentationReadback) {
        const auto accepted = submissionPlan.batches.begin() + executeResult.submittedBatchCount;
        if (std::any_of(submissionPlan.batches.begin(), accepted, [presentationWork](const auto &batch) {
                return std::find(batch.workItems.begin(), batch.workItems.end(), presentationWork) !=
                       batch.workItems.end();
            })) {
            m_resourceManager.AcceptFrameImageReadback(*m_presentationReadback, externalSync.completionEpoch);
        }
    }
    if (m_frameComputeSubmissionCallback && (executeResult.Succeeded() || !executeResult.submittedBatchCount ||
                                             executeResult.failureDrainResult == VK_SUCCESS))
        m_frameComputeSubmissionCallback(executeResult.Succeeded());
#if INFERNUX_FRAME_PROFILE
    _tNow = Clock::now();
    m_drawSubMs[1] += std::chrono::duration<double, std::milli>(_tNow - _tPrev).count();
    _tPrev = _tNow;
#endif

    if (executeResult.submittedBatchCount)
        m_lastSubmittedCompletionEpoch = externalSync.completionEpoch;
    m_frameSubmission.PublishWorkAccepted(submissionPlan, executeResult.batchTickets,
                                          executeResult.submittedBatchCount);
    if (executeResult.result == VK_ERROR_DEVICE_LOST)
        m_backend.Queues().FailWorkCompletions();
    const VkResult submitResult = executeResult.result;
    if (!executeResult.Succeeded()) {
        m_resourceManager.CancelFrameImageReadbacks(externalSync.completionEpoch);
        if (executeResult.submittedBatchCount && executeResult.failureDrainResult != VK_SUCCESS) {
            auto owners = m_frameSubmission.TakeResourceOwners();
            if (!owners.empty())
                m_deletionQueue.RetireAfter(externalSync.completionEpoch,
                                            [owners = std::move(owners)]() mutable { owners.clear(); });
            // The permanent frame-failure latch prevents Reset/reuse. This
            // epoch stays unsignaled until the strict shutdown owner drains.
        } else if (!m_backend.Queues().AbandonGraphicsFrameSlot(frameSlot)) {
            INXLOG_ERROR("Failed to restore graphics frame fence after submission failure");
        }
        // Earlier queue batches may already have executed. A failed terminal
        // submit is not permission to reset or replay their simulation state.
        throw std::runtime_error(
            std::string("Frame GPU submission failed: ") + vk::VkResultToString(submitResult) +
            (executeResult.submittedBatchCount ? " (work was already submitted)" : " (no work was submitted)"));
    } else {
        // The frame slot epoch was reserved immediately before recording and
        // is completed only by the terminal frame fence. Publish it now so
        // transient resource pools can retire exactly against this submission.
        m_lastSubmittedCompletionEpoch = externalSync.completionEpoch;
        m_frameSubmission.PublishAccepted(executeResult.completionTicket);
        auto owners = m_frameSubmission.TakeResourceOwners();
        if (!owners.empty())
            m_deletionQueue.RetireAfter(externalSync.completionEpoch,
                                        [owners = std::move(owners)]() mutable { owners.clear(); });
        (void)m_backend.Queues().AssociateFrameSlot(frameSlot, executeResult.completionTicket);
        if (asyncCompute)
            m_frameAsyncComputePrimed = true;
        if (asyncCompute)
            m_frameAsyncComputePrimedGeneration = asyncComputeGeneration;
        // Always retain the previous frame's terminal completion point. The
        // next frame may enter async particle execution after an edit/play or
        // graph-readiness transition, while this frame's Graphics lane still
        // consumes the same exported indirect buffers.
        m_previousFrameCompletion = executeResult.completionTicket;
        for (const auto ticket : executeResult.batchTickets)
            m_previousFrameQueueCompletions[static_cast<size_t>(ticket.queue)] = ticket;
    }
    if (gpuTiming && submitResult == VK_SUCCESS)
        m_gpuTimestampQueries.MarkSubmitted(m_currentFrame);
#if INFERNUX_FRAME_PROFILE
    _tNow = Clock::now();
    m_drawSubMs[2] += std::chrono::duration<double, std::milli>(_tNow - _tPrev).count();
    _tPrev = _tNow;
#endif

    if (phaseTimings) {
        const auto now = std::chrono::steady_clock::now();
        (*phaseTimings)[1] = std::chrono::duration<double, std::milli>(now - phaseStart).count();
        phaseStart = now;
    }
    const auto presentDeadline = std::exchange(m_nextPresentDeadline, {});
    PresentationTiming timing;
    if (presenting) {
        const bool paceDisplay =
            schedule == rhi::PresentationSchedule::DisplayPaced && !m_firstVisiblePresentationPending;
        static const bool auditPresent = SDL_getenv("INFERNUX_PRESENT_AUDIT") != nullptr;
        rhi::SubmissionTicket renderFinished;
        if (auditPresent) {
            const auto &tickets = executeResult.batchTickets;
            const auto graphics = std::find_if(tickets.rbegin(), tickets.rend(),
                                               [](auto ticket) { return ticket.queue == rhi::QueueRole::Graphics; });
            if (graphics != tickets.rend())
                renderFinished = *graphics;
        }
        const auto present = [this, imageIndex, paceDisplay, renderFinished,
                              epoch = externalSync.completionEpoch](uint64_t deadlineWaitNs) {
            QueuedPresentation receipt;
            auto &queues = m_backend.Queues();
            auto &swapchain = m_backend.Presentation();
            const bool audit = renderFinished.IsValid();
            const auto start = audit ? std::chrono::steady_clock::now() : std::chrono::steady_clock::time_point{};
            rhi::PresentationCallTiming call;
            receipt.result = swapchain.Present(queues, imageIndex, paceDisplay, audit ? &call : nullptr);
            const auto end = std::chrono::steady_clock::now();
            if (receipt.result == vk::SwapchainResult::Success)
                receipt.acceptedNs =
                    std::chrono::duration_cast<std::chrono::nanoseconds>(end.time_since_epoch()).count();
            if (audit) {
                const auto elapsed = std::chrono::duration_cast<std::chrono::nanoseconds>(end - start).count();
                SDL_Log("INFERNUX_PRESENT_CALL epoch=%llu accepted_ns=%llu mode=%d graphics_lane=%u compute_lane=%u "
                        "present_lane=%u graphics_signal=%llu completed_before=%llu completed_after=%llu "
                        "deadline_wait_ns=%llu lock_ns=%llu driver_ns=%llu swapchain_wall_ns=%lld result=%d",
                        static_cast<unsigned long long>(epoch), static_cast<unsigned long long>(receipt.acceptedNs),
                        static_cast<int>(swapchain.GetActivePresentMode()),
                        queues.GetSnapshot(rhi::QueueRole::Graphics).nativeLane,
                        queues.GetSnapshot(rhi::QueueRole::Compute).nativeLane,
                        queues.GetSnapshot(rhi::QueueRole::Present).nativeLane,
                        static_cast<unsigned long long>(renderFinished.serial),
                        static_cast<unsigned long long>(call.completedGraphicsBefore),
                        static_cast<unsigned long long>(call.completedGraphicsAfter),
                        static_cast<unsigned long long>(deadlineWaitNs),
                        static_cast<unsigned long long>(call.queueLockNs),
                        static_cast<unsigned long long>(call.driverNs), static_cast<long long>(elapsed),
                        static_cast<int>(receipt.result));
            }
            return receipt;
        };
        if (presentDeadline == std::chrono::steady_clock::time_point{} &&
            schedule != rhi::PresentationSchedule::Inline &&
            presentation.GetActivePresentMode() != VK_PRESENT_MODE_IMMEDIATE_KHR &&
            m_backend.Queues().HasIndependentPresentationQueue()) {
            // Keep one submitted image in flight. The next Host can service
            // input, Fixed and Update while the driver waits for the display.
            m_queuedPresentation = {};
            m_presentJob = JobSystem::Get().Schedule(
                [this, present, paceDisplay] {
                    m_queuedPresentation = present(0);
                    if (paceDisplay && m_queuedPresentation.result == vk::SwapchainResult::Success) {
                        // Leave a FIFO display slot before queuing another image. Some drivers
                        // block work queue submissions while a full display queue is presented.
                        const auto start =
                            auditPresent ? std::chrono::steady_clock::now() : std::chrono::steady_clock::time_point{};
                        const auto slot = m_backend.Presentation().WaitForDisplaySlot(50'000'000);
                        if (auditPresent)
                            SDL_Log("INFERNUX_PRESENT_DISPLAY_WAIT accepted_ns=%llu wait_ns=%lld result=%d",
                                    static_cast<unsigned long long>(m_queuedPresentation.acceptedNs),
                                    static_cast<long long>(std::chrono::duration_cast<std::chrono::nanoseconds>(
                                                               std::chrono::steady_clock::now() - start)
                                                               .count()),
                                    static_cast<int>(slot));
                        if (slot != vk::SwapchainResult::Success && slot != vk::SwapchainResult::SkipFrame)
                            m_queuedPresentation.result = slot;
                    }
                },
                JobDomain::Render, JobPriority::High, JobAffinity::WorkerOnly);
        } else {
            uint64_t deadlineWaitNs = 0;
            if (presentDeadline != std::chrono::steady_clock::time_point{}) {
                auto now = std::chrono::steady_clock::now();
                if (now < presentDeadline) {
                    const auto remNs =
                        std::chrono::duration_cast<std::chrono::nanoseconds>(presentDeadline - now).count();
                    if (remNs > 2'000'000)
                        SDL_DelayPrecise(static_cast<uint64_t>(remNs - 1'800'000));
                    while (std::chrono::steady_clock::now() < presentDeadline) {
#if defined(_MSC_VER) || defined(__x86_64__) || defined(__i386__)
                        _mm_pause();
#else
                        std::this_thread::yield();
#endif
                    }
                    if (auditPresent)
                        deadlineWaitNs =
                            std::chrono::duration_cast<std::chrono::nanoseconds>(std::chrono::steady_clock::now() - now)
                                .count();
                }
            }
            const auto receipt = present(deadlineWaitNs);
            ApplyPresentationResult(receipt);
            timing.acceptedNs = receipt.acceptedNs;
        }
    }
#if INFERNUX_FRAME_PROFILE
    _tNow = Clock::now();
    m_drawSubMs[3] += std::chrono::duration<double, std::milli>(_tNow - _tPrev).count();

    ++m_drawSubCount;
#endif

    // Advance frame
    m_currentFrame = (m_currentFrame + 1) % m_maxFramesInFlight;
    if (phaseTimings && presenting)
        (*phaseTimings)[2] =
            std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - phaseStart).count();
    return timing;
} catch (...) {
    m_frameSubmission.DiscardPublications();
    if (!m_frameFailure)
        m_frameFailure = std::current_exception();
    throw;
}

void InxVkCoreModular::InvalidateDrawBufferCaches() noexcept
{
    ++m_drawListActivation;
    m_staticInstanceRanges.clear();
    m_staticFilteredListCaches.clear();
    m_shadowScratchValid = false;
}

const std::shared_ptr<InxMaterial> &InxVkCoreModular::GetDrawMaterial(const DrawCall &draw)
{
    if (draw.material)
        return draw.material;
    if (!m_cachedDefaultLit)
        m_cachedDefaultLit = AssetRegistry::Instance().GetBuiltinMaterial("DefaultLit");
    return m_cachedDefaultLit;
}

void InxVkCoreModular::SetDrawCalls(const std::vector<DrawCall> *drawCalls, bool forceRefresh, uint64_t bufferIdentity)
{
    const bool metadataMatches = m_drawListBufferRevision == m_objectBufferRevision &&
                                 m_drawListRenderMetaRevision == m_shaderCache.GetRenderMetaRevision() &&
                                 m_drawListMaterialRoutingRevision == InxMaterial::GetRoutingPublicationRevision() &&
                                 (!drawCalls || m_drawListMetadata.size() == drawCalls->size());
    if (!forceRefresh && m_drawCallsPtr == drawCalls && m_drawListMetadataSource == drawCalls && metadataMatches)
        return;

    // When only instance poses changed (same object/material/buffer identity), invalidate the
    // instance upload cache without tearing down and rehashing the 8k+ per-object metadata table.
    if (drawCalls && bufferIdentity != 0 && m_drawListBufferIdentity == bufferIdentity && metadataMatches &&
        !m_drawListMetadata.empty()) {
        const bool keepShadowScratch =
            m_shadowScratchValid && (m_shadowDrawCallsPtr ? m_shadowScratchBufferIdentity != 0
                                                          : m_shadowScratchBufferIdentity == bufferIdentity);
        InvalidateDrawBufferCaches();
        m_shadowScratchValid = keepShadowScratch;
        m_drawCallsPtr = drawCalls;
        m_drawListMetadataSource = drawCalls;
        m_skyboxDrawListSource = drawCalls;
        return;
    }

    InvalidateDrawBufferCaches();
    m_drawCallsPtr = drawCalls;
    m_drawListMetadataSource = drawCalls;
    m_drawListBufferRevision = 0;
    m_drawListBufferIdentity = 0;
    m_drawListRenderMetaRevision = m_shaderCache.GetRenderMetaRevision();
    m_drawListMetadata.clear();
    m_drawListMaterialRoutingRevision = InxMaterial::GetRoutingPublicationRevision();
    m_skyboxDrawListSource = drawCalls;
    m_skyboxDrawCallIndices.clear();

    // Track only the small unique queue set. Sorting one queue value per
    // DrawCall costs more than the empty render-pass scans this replaces.
    m_drawQueueValues.clear();
    m_drawQueueValuesOverflow = false;
    if (!drawCalls)
        return;
    constexpr size_t kTrackedQueueLimit = 32;
    m_drawListMetadata.reserve(drawCalls->size());
    m_skyboxDrawCallIndices.reserve(1);
    m_drawQueueValues.reserve(kTrackedQueueLimit);
    std::unordered_set<InxMaterial *> preparedMaterials;
    for (size_t drawCallIndex = 0; drawCallIndex < drawCalls->size(); ++drawCallIndex) {
        const DrawCall &drawCall = (*drawCalls)[drawCallIndex];
        const auto &owner = GetDrawMaterial(drawCall);
        InxMaterial *material = owner.get();
        // Queue and pass-tag filtering must see the shader's complete defaults
        // before any pass can initialize its GPU pipeline lazily.
        if (material && preparedMaterials.insert(material).second)
            PrepareMaterialRenderState(owner);
        const int queue = material ? material->GetRenderQueue() : 2000;
        if (drawCall.identity.domain == RenderDomain::Skybox)
            m_skyboxDrawCallIndices.push_back(drawCallIndex);
        const auto bufferIt = m_perObjectBuffers.find(drawCall.objectId);
        if (bufferIt != m_perObjectBuffers.end()) {
            m_drawListMetadata.push_back({drawCall.objectId, material, queue, bufferIt->second.vertexBuffer,
                                          bufferIt->second.indexBuffer, bufferIt->second.indexCount,
                                          bufferIt->second.residentVertexHandle, bufferIt->second.indexFormat,
                                          bufferIt->second.requestedGeometryReady});
        } else {
            m_drawListMetadata.push_back({drawCall.objectId, material, queue, {}, {}, 0});
        }
        if (DrawSetForDomain(drawCall.identity.domain) != RenderDrawSet::Scene)
            continue;
        if (m_drawQueueValuesOverflow)
            continue;
        if (std::find(m_drawQueueValues.begin(), m_drawQueueValues.end(), queue) != m_drawQueueValues.end())
            continue;
        if (m_drawQueueValues.size() == kTrackedQueueLimit) {
            m_drawQueueValuesOverflow = true;
            m_drawQueueValues.clear();
            // Keep building per-draw metadata after the small queue-summary
            // optimization overflows; DrawSceneFiltered still benefits from
            // the cached buffer entries on large/mixed queue lists.
            continue;
        }
        m_drawQueueValues.push_back(queue);
    }
    m_drawListBufferRevision = m_objectBufferRevision;
    m_drawListBufferIdentity = bufferIdentity;
    m_drawListRenderMetaRevision = m_shaderCache.GetRenderMetaRevision();
    m_drawListMaterialRoutingRevision = InxMaterial::GetRoutingPublicationRevision();
}

void InxVkCoreModular::SetShadowDrawCalls(const std::vector<DrawCall> *drawCalls, bool forceRefresh,
                                          uint64_t bufferIdentity)
{
    const bool metadataMatches = m_shadowListBufferRevision == m_objectBufferRevision &&
                                 m_shadowListRenderMetaRevision == m_shaderCache.GetRenderMetaRevision() &&
                                 m_shadowListMaterialRoutingRevision == InxMaterial::GetRoutingPublicationRevision() &&
                                 (!drawCalls || m_shadowListMetadata.size() == drawCalls->size());
    if (!forceRefresh && m_shadowDrawCallsPtr == drawCalls && m_shadowListMetadataSource == drawCalls &&
        metadataMatches)
        return;

    if (drawCalls && bufferIdentity != 0 && m_shadowListBufferIdentity == bufferIdentity && metadataMatches &&
        !m_shadowListMetadata.empty()) {
        m_shadowDrawCallsPtr = drawCalls;
        m_shadowListMetadataSource = drawCalls;
        m_shadowScratchValid = m_shadowScratchValid && m_shadowScratchBufferIdentity == bufferIdentity;
        return;
    }

    m_shadowDrawCallsPtr = drawCalls;
    m_shadowScratchValid = false;
    m_shadowListMetadataSource = drawCalls;
    m_shadowListBufferRevision = 0;
    m_shadowListBufferIdentity = 0;
    m_shadowListRenderMetaRevision = m_shaderCache.GetRenderMetaRevision();
    m_shadowListMetadata.clear();
    m_shadowListMaterialRoutingRevision = InxMaterial::GetRoutingPublicationRevision();
    if (!drawCalls)
        return;

    m_shadowListMetadata.reserve(drawCalls->size());
    std::unordered_set<InxMaterial *> preparedMaterials;
    for (const DrawCall &drawCall : *drawCalls) {
        const auto &owner = GetDrawMaterial(drawCall);
        InxMaterial *material = owner.get();
        if (material && preparedMaterials.insert(material).second)
            PrepareMaterialRenderState(owner);
        const auto bufferIt = m_perObjectBuffers.find(drawCall.objectId);
        if (bufferIt != m_perObjectBuffers.end()) {
            m_shadowListMetadata.push_back({drawCall.objectId, material, material ? material->GetRenderQueue() : 2000,
                                            bufferIt->second.vertexBuffer, bufferIt->second.indexBuffer,
                                            bufferIt->second.indexCount, bufferIt->second.residentVertexHandle,
                                            bufferIt->second.indexFormat});
        } else {
            m_shadowListMetadata.push_back(
                {drawCall.objectId, material, material ? material->GetRenderQueue() : 2000, {}, {}, 0});
        }
    }
    m_shadowListBufferRevision = m_objectBufferRevision;
    m_shadowListBufferIdentity = bufferIdentity;
    m_shadowListRenderMetaRevision = m_shaderCache.GetRenderMetaRevision();
    m_shadowListMaterialRoutingRevision = InxMaterial::GetRoutingPublicationRevision();
}

void InxVkCoreModular::ReleaseActiveDrawLists() noexcept
{
    m_drawCallsPtr = nullptr;
    m_shadowDrawCallsPtr = nullptr;
    m_drawListMetadataSource = nullptr;
    m_shadowListMetadataSource = nullptr;
    m_skyboxDrawListSource = nullptr;
    m_drawListBufferRevision = 0;
    m_shadowListBufferRevision = 0;

    m_drawListMetadata.clear();
    m_shadowListMetadata.clear();
    m_skyboxDrawCallIndices.clear();
    m_drawQueueValues.clear();
    m_drawQueueValuesOverflow = false;
    m_staticInstanceRanges.clear();
    m_staticFilteredListCaches.clear();
    m_staticInstanceRangeFrame = UINT64_MAX;
    m_drawListActivation = 0;

    m_eligibleScratch.clear();
    m_opaqueOrder.clear();
    m_shadowDrawScratch.clear();
    m_shadowBindlessIndicesScratch.clear();
    m_shadowCullGroups.Clear();
    m_shadowAllVisible.clear();
    m_shadowScratchValid = false;
    m_shadowScratchStatic = false;
    m_shadowScratchUniformBatch = false;
    m_shadowViewVisible.clear();
    m_resolvedShadowMaterialsScratch.clear();
    m_cachedDefaultLit.reset();
}

// ============================================================================
// Filtered draw — renders only draw calls within a queue range
// ============================================================================

ShaderProgramPublication InxVkCoreModular::ResolveMeshPassProgram(MaterialRenderData &forward,
                                                                  ShaderCompileTarget target, bool visibleInstances,
                                                                  bool alphaClipEnabled)
{
    if (visibleInstances || target != ShaderCompileTarget::Forward || !alphaClipEnabled) {
        // A geometry publication can change the visible population without
        // changing the committed shader. Skip entry lookup and the owning
        // program-key copies on subsequent preparations of the same pass.
        const auto slot =
            (static_cast<uint32_t>(target) << 2) | (visibleInstances ? 2u : 0u) | (alphaClipEnabled ? 1u : 0u);
        for (const auto &[key, cached] : forward.meshPassPrograms) {
            if (key == slot)
                return cached;
        }
        // Every semantic pass belongs to the same committed generation as
        // Forward. The material may currently hold a rejected shader pair,
        // so resolving from the mutable asset fields would mix two ABIs.
        const ShaderStagePair &stages = forward.programKey.stages;
        const auto &artifact = forward.shaderArtifact;
        if (!artifact || artifact->key != forward.programKey || !artifact->FindVariant(target)) {
            if (target == ShaderCompileTarget::Normal || target == ShaderCompileTarget::BaseColor) {
                static std::unordered_set<std::string> reportedMissingGeometryVariants;
                const std::string diagnosticKey = stages.ToString() + "|" + ShaderCompileTargetName(target);
                if (reportedMissingGeometryVariants.insert(diagnosticKey).second) {
                    INXLOG_ERROR(ShaderCompileTargetName(target), " buffer draw skipped: material shader program '",
                                 stages.ToString(), "' has no compiled ", ShaderCompileTargetName(target), " variant");
                }
            }
            return {};
        }
        auto program = m_shaderCache.MaterializeProgramVariant(artifact, target, forward.shaderProgram,
                                                               visibleInstances, alphaClipEnabled);
        if (!program)
            return {};
        forward.meshPassPrograms.emplace_back(slot, program);
        return program;
    }
    return forward.shaderProgram;
}

bool InxVkCoreModular::PrepareMeshPassPipeline(const std::shared_ptr<InxMaterial> &material,
                                               const MaterialPassPipelineDescriptor &pass, bool visibleInstances,
                                               GraphMaterialFilter filter)
{
    auto *forward = ResolveMeshMaterial(material);
    std::optional<size_t> hash;
    return !forward || PrepareMeshPassPipeline(*material, *forward, hash, pass, visibleInstances, filter);
}

bool InxVkCoreModular::PrepareMeshPassPipeline(const InxMaterial &material, MaterialRenderData &forward,
                                               std::optional<size_t> &materialHash,
                                               const MaterialPassPipelineDescriptor &pass, bool visibleInstances,
                                               GraphMaterialFilter filter)
{
    if (!SceneDrawMatchesMaterial(filter, forward.shaderArtifact.get()))
        return true;
    const auto program =
        ResolveMeshPassProgram(forward, pass.target, visibleInstances, material.GetRenderState().alphaClipEnabled);
    if (!program)
        return true;
    if (!materialHash)
        materialHash = material.GetPipelineHash();
    return m_materialPipelineManager.PrepareScenePassPipeline(material, *materialHash, program, pass);
}

void InxVkCoreModular::SortOpaqueDraws(bool reuseOrder)
{
    const auto less = [](const SortableDrawCall &a, const SortableDrawCall &b) {
        const bool clipA = a.material && a.material->GetRenderState().alphaClipEnabled;
        const bool clipB = b.material && b.material->GetRenderState().alphaClipEnabled;
        if (clipA != clipB)
            return !clipA;
        const int qA = a.material ? a.material->GetRenderState().renderQueue : 0;
        const int qB = b.material ? b.material->GetRenderState().renderQueue : 0;
        if (qA != qB)
            return qA < qB;
        if (a.materialHash != b.materialHash)
            return a.materialHash < b.materialHash;
        if (a.vertexBuf != b.vertexBuf)
            return a.vertexBuf < b.vertexBuf;
        if (a.indexBuf != b.indexBuf)
            return a.indexBuf < b.indexBuf;
        return static_cast<uint32_t>(a.indexFormat) < static_cast<uint32_t>(b.indexFormat);
    };
    auto &draws = m_eligibleScratch;
    if (std::is_sorted(draws.begin(), draws.end(), less))
        return;

    // Visibility groups by material address and geometry, while opaque
    // passes sort by material hash. Keep the exact permutation of an
    // unchanged comparator input, including the order of equivalent keys.
    if (!reuseOrder || draws.size() < 256 || draws.size() > UINT32_MAX) {
        std::sort(draws.begin(), draws.end(), less);
        return;
    }
    const auto matches = [](const OpaqueOrderEntry &key, const SortableDrawCall &draw) {
        return key.materialHash == draw.materialHash && key.vertex == draw.vertexBuf && key.index == draw.indexBuf &&
               key.format == draw.indexFormat &&
               key.renderQueue == (draw.material ? draw.material->GetRenderState().renderQueue : 0) &&
               key.alphaClip == (draw.material && draw.material->GetRenderState().alphaClipEnabled);
    };
    if (m_opaqueOrder.size() == draws.size() &&
        std::equal(m_opaqueOrder.begin(), m_opaqueOrder.end(), draws.begin(), matches)) {
        m_opaqueOrderScratch.reserve(draws.size());
        for (const auto &key : m_opaqueOrder)
            m_opaqueOrderScratch.push_back(draws[key.ordinal]);
        draws.swap(m_opaqueOrderScratch);
        m_opaqueOrderScratch.clear();
        return;
    }

    m_opaqueOrder.clear();
    m_opaqueOrder.reserve(draws.size());
    for (auto &draw : draws) {
        draw.sortOrdinal = static_cast<uint32_t>(m_opaqueOrder.size());
        m_opaqueOrder.push_back({draw.materialHash, draw.vertexBuf, draw.indexBuf,
                                 draw.material ? draw.material->GetRenderState().renderQueue : 0, draw.indexFormat,
                                 draw.material && draw.material->GetRenderState().alphaClipEnabled, 0});
    }
    std::sort(draws.begin(), draws.end(), less);
    for (size_t i = 0; i < draws.size(); ++i)
        m_opaqueOrder[i].ordinal = draws[i].sortOrdinal;
}

void InxVkCoreModular::DrawSceneFiltered(
    VkCommandBuffer cmdBuf, uint32_t width, uint32_t height, rhi::BindGroupHandle perViewGroup,
    vk::ViewGlobalsBinding &viewGlobals, const glm::mat4 &viewMatrix, RenderDrawSet drawSet, int queueMin, int queueMax,
    const std::string &sortMode, const std::string &overrideMaterial, const std::string &passTag,
    const MaterialPassPipelineDescriptor *pipelineDescriptor, GraphMaterialFilter materialFilter,
    const RendererSelection *selection, uint64_t excludedObjectId, bool requireSourceDepthWrite,
    RenderInstanceHistory *motionHistory, const std::shared_ptr<InxMaterial> &overridePublication,
    VkSceneMeshVisibility *meshVisibility)
{
    const MaterialPassPipelineDescriptor activePass =
        pipelineDescriptor ? *pipelineDescriptor : m_materialPipelineManager.GetDefaultPassPipelineDescriptor();
    if (!activePass.IsValid()) {
        INXLOG_ERROR("DrawSceneFiltered received an invalid ", ShaderCompileTargetName(activePass.target),
                     " pass pipeline descriptor");
        return;
    }
    const VkDescriptorSet perViewDescriptorSet = m_backend.Device().GetRhiDevice().Resolve(perViewGroup);
    if (perViewDescriptorSet == VK_NULL_HANDLE) {
        INXLOG_ERROR("DrawSceneFiltered received an invalid per-view bind group");
        return;
    }
    // One-shot diagnostic: log queue-range filtering for first N frames
    static int s_filterDiagFrames = 0;

#if INFERNUX_FRAME_PROFILE
    using Clock = std::chrono::high_resolution_clock;
    const auto totalStart = Clock::now();
    auto stageStart = totalStart;
#endif

    // Fast early-out when no draw calls are staged
    if (((!meshVisibility || meshVisibility->heads.empty()) && drawCalls().empty()) ||
        (selection && selection->Size() == 0))
        return;

    bool visibilityMayHaveQueue = meshVisibility && !meshVisibility->heads.empty();
    if (drawSet == RenderDrawSet::Scene) {
        const auto queueInRange = [queueMin, queueMax](int queue) { return queue >= queueMin && queue <= queueMax; };
        const bool directMayHaveQueue =
            !drawCalls().empty() && (m_drawQueueValuesOverflow ||
                                     std::any_of(m_drawQueueValues.begin(), m_drawQueueValues.end(), queueInRange));
        visibilityMayHaveQueue =
            visibilityMayHaveQueue &&
            std::any_of(meshVisibility->headQueueValues.begin(), meshVisibility->headQueueValues.end(), queueInRange);
        if (!directMayHaveQueue && !visibilityMayHaveQueue)
            return;
    }
#if INFERNUX_FRAME_PROFILE
    ++m_drawSceneFilteredCalls;
#endif

    VkViewport viewport{};
    viewport.x = 0.0f;
    viewport.y = 0.0f;
    viewport.width = static_cast<float>(width);
    viewport.height = static_cast<float>(height);
    viewport.minDepth = 0.0f;
    viewport.maxDepth = 1.0f;
    vkCmdSetViewport(cmdBuf, 0, 1, &viewport);

    VkRect2D scissor{};
    scissor.offset = {0, 0};
    scissor.extent = {width, height};
    vkCmdSetScissor(cmdBuf, 0, 1, &scissor);

    // Resolve override material (if specified)
    InxMaterial *overrideMatRaw = nullptr;
    std::shared_ptr<InxMaterial> overrideMatOwner; // keeps alive during this scope
    if (selection) {
        overrideMatOwner = selection->Material();
        overrideMatRaw = overrideMatOwner.get();
    } else if (overridePublication) {
        overrideMatOwner = overridePublication;
        overrideMatRaw = overrideMatOwner.get();
    } else if (!overrideMaterial.empty()) {
        auto &registry = AssetRegistry::Instance();
        overrideMatOwner = registry.GetBuiltinMaterial(overrideMaterial);
        if (!overrideMatOwner)
            overrideMatOwner = registry.LoadAsset<InxMaterial>(overrideMaterial, ResourceType::Material);
        overrideMatRaw = overrideMatOwner.get();
    }

    // ---- Collect eligible draw calls (queue filter + frustum cull) ----
    m_eligibleScratch.clear();

    const auto &activeDrawCalls = drawCalls();
    const bool skyboxPass = drawSet == RenderDrawSet::Skybox;
    const uint64_t materialPublicationGeneration = m_materialPipelineManager.GetPipelinePublicationGeneration();
    auto staticFilterCache = m_staticFilteredListCaches.end();
    if (!meshVisibility && !selection && excludedObjectId == 0 && !requireSourceDepthWrite &&
        overrideMaterial.empty() && sortMode != "back_to_front" &&
        materialFilter != GraphMaterialFilter::DynamicMotion) {
        staticFilterCache =
            std::find_if(m_staticFilteredListCaches.begin(), m_staticFilteredListCaches.end(),
                         [&](const StaticFilteredListCache &cache) {
                             return cache.drawListActivation == m_drawListActivation &&
                                    cache.materialPublicationGeneration == materialPublicationGeneration &&
                                    cache.queueMin == queueMin && cache.queueMax == queueMax &&
                                    cache.drawSet == drawSet && cache.target == activePass.target &&
                                    cache.materialFilter == materialFilter && cache.sortMode == sortMode &&
                                    cache.passTag == passTag;
                         });
    }
    const bool reusedStaticFilter = staticFilterCache != m_staticFilteredListCaches.end();
    uint64_t staticFilteredSequenceKey = reusedStaticFilter ? staticFilterCache->sequenceKey : 0;
    const bool hasListMetadata = m_drawListMetadataSource == m_drawCallsPtr &&
                                 m_drawListMetadata.size() == activeDrawCalls.size() &&
                                 m_drawListBufferRevision == m_objectBufferRevision;
    // This is only populated when an unusual caller stages draw calls before
    // their object buffers become available. It preserves ownership for the
    // remainder of this recording without adding shared_ptr traffic to the
    // normal per-pass loop.
    std::vector<DrawListMetadata> fallbackBufferLeases;
    if (!hasListMetadata)
        fallbackBufferLeases.reserve(activeDrawCalls.size());
    const bool hasCachedSkyboxIndices =
        skyboxPass && m_skyboxDrawListSource == m_drawCallsPtr && !m_skyboxDrawCallIndices.empty();
    const bool hasExcludedVisibilityIndices = meshVisibility && !skyboxPass &&
                                              activeDrawCalls.data() == meshVisibility->sourceDrawsData &&
                                              activeDrawCalls.size() == meshVisibility->sourceDrawsSize;
    const bool allCoveredByMeshVisibility =
        meshVisibility && !skyboxPass && meshVisibility->excludedDrawIndices.empty() &&
        (hasExcludedVisibilityIndices ||
         (m_shadowDrawCallsPtr && m_shadowDrawCallsPtr->data() == meshVisibility->sourceDrawsData &&
          m_shadowDrawCallsPtr->size() == meshVisibility->sourceDrawsSize));
    const size_t candidateCount = allCoveredByMeshVisibility     ? 0
                                  : hasCachedSkyboxIndices       ? m_skyboxDrawCallIndices.size()
                                  : hasExcludedVisibilityIndices ? meshVisibility->excludedDrawIndices.size()
                                                                 : activeDrawCalls.size();
    size_t filterCandidateCount = 0;
    for (size_t candidateIndex = 0; !reusedStaticFilter && candidateIndex < candidateCount; ++candidateIndex) {
        const size_t drawCallIndex = hasCachedSkyboxIndices ? m_skyboxDrawCallIndices[candidateIndex]
                                     : hasExcludedVisibilityIndices
                                         ? meshVisibility->excludedDrawIndices[candidateIndex]
                                         : candidateIndex;
        ++filterCandidateCount;
        const DrawCall &dc = activeDrawCalls[drawCallIndex];
        if (meshVisibility && meshVisibility->ContainsInstance(activeDrawCalls, drawCallIndex, dc.identity))
            continue;
        if (excludedObjectId != 0 && dc.objectId == excludedObjectId)
            continue;
        const DrawListMetadata *metadata = hasListMetadata ? &m_drawListMetadata[drawCallIndex] : nullptr;
        const auto &drawMaterial = GetDrawMaterial(dc);
        const auto binding = ResolveSceneDrawMaterial(dc, drawMaterial, selection, overrideMatOwner);
        if (!binding.material)
            continue;
        const auto *parameters = binding.parameters;
        const InxMaterial *expectedMaterial = drawMaterial.get();
        const uint64_t requiredIndexEnd = static_cast<uint64_t>(dc.indexStart) + dc.indexCount;
        if (metadata && (metadata->objectId != dc.objectId || metadata->material != expectedMaterial))
            metadata = nullptr;
        // The lease can still hold the previous published geometry of an
        // every-frame dynamic mesh whose fresh upload has not been published
        // yet (async/fence transfer). A whole-buffer draw (inline meshes use
        // indexStart==0, vertexStart==0) can safely present the complete
        // previous geometry for that frame; dropping the object instead makes
        // moving LineRenderer trails flicker on every growth frame.
        uint32_t indexCountClamp = 0;
        if (metadata && requiredIndexEnd > metadata->indexCapacity) {
            if (dc.indexStart == 0 && dc.vertexStart == 0 && metadata->indexCapacity > 0 &&
                metadata->HasVertexBuffer() && metadata->indexBuffer) {
                indexCountClamp = static_cast<uint32_t>(metadata->indexCapacity);
            } else {
                metadata = nullptr;
            }
        }
        if (!dc.frustumVisible)
            continue;
        if (drawSet != DrawSetForDomain(dc.identity.domain))
            continue;

        const auto *materialOwner = binding.material;
        InxMaterial *material =
            overrideMatRaw ? overrideMatRaw : (metadata ? metadata->material : materialOwner->get());
        if (!material)
            continue;
        // The semantic Depth target forces depth-write on. During alternate
        // scene-depth replay, exclude sources whose original Forward pipeline
        // only wrote color, or they would become new (incorrect) occluders.
        if (requireSourceDepthWrite && !material->GetRenderState().depthWriteEnable)
            continue;

        // Filtering describes which source renderers participate in the pass.
        // An override material only changes how an accepted renderer is drawn;
        // it must not replace the source queue or pass tag used for selection.
        const InxMaterial *sourceMaterial = metadata ? metadata->material : expectedMaterial;
        const int queue = metadata ? metadata->renderQueue
                                   : (sourceMaterial ? sourceMaterial->GetRenderQueue() : material->GetRenderQueue());
        const auto &sourceTag = sourceMaterial ? sourceMaterial->GetPassTag() : material->GetPassTag();
        if (!skyboxPass &&
            !SceneDrawMatchesSource(queue, sourceTag, queueMin, queueMax, passTag, overrideMatRaw != nullptr))
            continue;

        if (materialFilter != GraphMaterialFilter::All) {
            const auto *committed = ResolveMeshMaterial(*materialOwner);
            const auto *artifact = committed ? committed->shaderArtifact.get() : nullptr;
            if (!SceneDrawMatchesMaterial(materialFilter, artifact))
                continue;
            if (materialFilter == GraphMaterialFilter::DynamicMotion && overrideMatRaw == nullptr &&
                selection == nullptr && motionHistory != nullptr && !dc.skinBoneMatrices && !dc.isLineGeometry &&
                !dc.devicePose.value && IsSceneMeshVisibilityMaterial(*material) &&
                material->GetVertShaderName() == kStandardVertexShaderId &&
                SceneDrawMatchesMaterial(GraphMaterialFilter::DeferredCompatible, artifact)) {
                const auto *prev = motionHistory->Previous(dc.identity, dc.skinContinuity, dc.devicePose);
                if (prev && !prev->devicePose.value && prev->model == dc.worldMatrix) {
                    // Camera motion supplies the pixels, but the instance must remain in next frame's history.
                    motionHistory->Record(dc.identity, dc.worldMatrix, dc.skinBoneMatrices, dc.skinContinuity,
                                          dc.devicePose);
                    continue;
                }
            }
        }

        // Compute view-space depth for transparent sort only.
        // Opaque front_to_back groups by material hash + vertex buffer
        // (stable order), so depth sort is unnecessary and its O(N log N)
        // cost every frame is avoided via the is_sorted() early-out.
        float sortKey = 0.0f;
        if (sortMode == "back_to_front") {
            if (dc.devicePose.value) {
                if (m_reportedPoseTransparency.insert(material->GetMaterialKey()).second)
                    INXLOG_ERROR("Material '", material->GetName(),
                                 "' cannot draw a device pose with CPU transparency sorting; this draw is suspended");
                continue;
            }
            sortKey = SceneDrawViewDepth(dc, viewMatrix);
        }

        // Material + mesh hash for grouping optimization
        size_t matHash = std::hash<void *>{}(static_cast<void *>(material));
        if (dc.devicePose.value) {
            const auto poseHash = rhi::HandleHash<rhi::BufferTag>{}(dc.devicePose.value->models->GetBuffer());
            matHash ^= poseHash + 0x9e3779b9u + (matHash << 6u) + (matHash >> 2u);
        }
        if (parameters && *parameters) {
            const size_t parameterHash = std::hash<const void *>{}(parameters->get());
            matHash ^= parameterHash + 0x9e3779b9u + (matHash << 6u) + (matHash >> 2u);
        }
        const DrawListMetadata *bufferLease =
            metadata && metadata->HasVertexBuffer() && metadata->indexBuffer ? metadata : nullptr;
        if (!bufferLease) {
            const auto bufferIt = m_perObjectBuffers.find(dc.objectId);
            if (bufferIt != m_perObjectBuffers.end() && bufferIt->second.HasVertexBuffer() &&
                bufferIt->second.indexBuffer) {
                if (requiredIndexEnd <= bufferIt->second.indexCount) {
                    fallbackBufferLeases.push_back({dc.objectId, material, queue, bufferIt->second.vertexBuffer,
                                                    bufferIt->second.indexBuffer, bufferIt->second.indexCount,
                                                    bufferIt->second.residentVertexHandle,
                                                    bufferIt->second.indexFormat});
                    bufferLease = &fallbackBufferLeases.back();
                } else if (dc.indexStart == 0 && dc.vertexStart == 0 && bufferIt->second.indexCount > 0) {
                    // Same stale-lease fallback as the metadata path above.
                    fallbackBufferLeases.push_back({dc.objectId, material, queue, bufferIt->second.vertexBuffer,
                                                    bufferIt->second.indexBuffer, bufferIt->second.indexCount,
                                                    bufferIt->second.residentVertexHandle,
                                                    bufferIt->second.indexFormat});
                    bufferLease = &fallbackBufferLeases.back();
                    indexCountClamp = static_cast<uint32_t>(bufferIt->second.indexCount);
                }
            }
        }
        const VkBuffer vb = bufferLease ? bufferLease->GetVertexHandle() : VK_NULL_HANDLE;
        const VkBuffer ib = bufferLease ? bufferLease->indexBuffer->GetBuffer() : VK_NULL_HANDLE;

        m_eligibleScratch.push_back(
            {&dc, sortKey, matHash, vb, ib, materialOwner, material, indexCountClamp, parameters,
             bufferLease ? bufferLease->indexFormat : MeshIndexFormat::UInt32,
             bufferLease ? bufferLease->GetVertexUpload() : rhi::SubmissionTicket{},
             bufferLease ? bufferLease->indexBuffer->GetUploadSubmission() : rhi::SubmissionTicket{}});
    }

    const auto recordIndirectMotion = [&](size_t firstSource, size_t sourceCount) {
        if (meshVisibility->historyRehashGeneration != motionHistory->RehashGeneration() ||
            meshVisibility->historyTableSlots.size() != meshVisibility->sources.size()) {
            meshVisibility->historyTableSlots.assign(meshVisibility->sources.size(), SIZE_MAX);
            meshVisibility->historyRehashGeneration = motionHistory->RehashGeneration();
        }
        for (size_t index = firstSource; index < firstSource + sourceCount; ++index) {
            const auto &draw = *meshVisibility->sources[index].dc;
            size_t slot = meshVisibility->historyTableSlots[index];
            if (slot != SIZE_MAX && meshVisibility->historyRehashGeneration == motionHistory->RehashGeneration()) {
                motionHistory->RecordKnownSlot(slot, draw.worldMatrix, draw.skinBoneMatrices, draw.skinContinuity,
                                               draw.devicePose);
            } else {
                const uint64_t genBefore = motionHistory->RehashGeneration();
                slot = motionHistory->RecordReturningSlot(draw.identity, draw.worldMatrix, draw.skinBoneMatrices,
                                                          draw.skinContinuity, draw.devicePose);
                if (motionHistory->RehashGeneration() != genBefore) {
                    meshVisibility->historyTableSlots.assign(meshVisibility->sources.size(), SIZE_MAX);
                    meshVisibility->historyRehashGeneration = motionHistory->RehashGeneration();
                }
                meshVisibility->historyTableSlots[index] = slot;
            }
        }
    };

    if (meshVisibility && (drawSet != RenderDrawSet::Scene || visibilityMayHaveQueue)) {
        for (const auto &head : meshVisibility->heads) {
            if (!meshVisibility->IntersectsCameraLayers(head))
                continue;
            auto entry = meshVisibility->sources[head.firstInstance];
            const InxMaterial &material = *entry.material;
            if (!SceneDrawMatchesSource(material.GetRenderQueue(), material.GetPassTag(), queueMin, queueMax, passTag,
                                        false))
                continue;
            if (materialFilter != GraphMaterialFilter::All) {
                if (materialFilter == GraphMaterialFilter::DynamicMotion) {
                    if (head.stationaryCameraMotion) {
                        if (motionHistory)
                            recordIndirectMotion(head.firstInstance,
                                                 meshVisibility->plan.batches[head.batch].instanceCount);
                        continue;
                    }
                } else {
                    const auto *committed = ResolveMeshMaterial(*entry.materialOwner);
                    if (!SceneDrawMatchesMaterial(materialFilter,
                                                  committed ? committed->shaderArtifact.get() : nullptr))
                        continue;
                }
            }
            entry.visibilityBatch = head.batch;
            entry.visibilityFirst = head.firstInstance;
            m_eligibleScratch.push_back(entry);
        }
    }

    // A stable static publication already owns a sorted, fully resolved list.
    // Read it in place instead of copying tens of thousands of entries back
    // into the frame scratch on every pass. The scratch remains the mutable
    // source while a cache is built for the first time.
    const std::vector<SortableDrawCall> &eligibleDraws =
        reusedStaticFilter ? staticFilterCache->draws : m_eligibleScratch;

    // Diagnostic: log per-call eligible count with queue range
    if (s_filterDiagFrames < 3) {
        INXLOG_DEBUG("[DrawSceneFiltered] queue=[", queueMin, ",", queueMax, "] totalDC=", drawCalls().size(),
                     " eligible=", eligibleDraws.size());
        ++s_filterDiagFrames;
    }

#if INFERNUX_FRAME_PROFILE
    auto stageNow = Clock::now();
    m_drawSubMs[6] += std::chrono::duration<double, std::milli>(stageNow - stageStart).count();
    stageStart = stageNow;
    m_drawSceneFilteredEligible += static_cast<uint64_t>(eligibleDraws.size());
#endif

    if (eligibleDraws.empty()) {
        if (skyboxPass) {
            static int s_emptySkyboxDiagCount = 0;
            if (s_emptySkyboxDiagCount < 8) {
                INXLOG_DEBUG("[DrawSceneFiltered] SkyboxPass candidates=", filterCandidateCount,
                             " eligible=0 materialResolve=0 materialCacheHits=0 materialUpdates=0 issued=0");
                ++s_emptySkyboxDiagCount;
            }
        }
#if INFERNUX_FRAME_PROFILE
        m_drawSubMs[5] += std::chrono::duration<double, std::milli>(Clock::now() - totalStart).count();
#endif
        return;
    }

    // ---- Sort if requested (skip for 0-1 elements) ----
    // Uniform-batch fast path: when every eligible entry shares the same
    // material hash and vertex/index buffer pair, all entries will be emitted as a
    // single instanced draw regardless of ordering.  Sorting would only
    // permute elements within that single batch, so we skip it entirely.
    bool uniformBatch = reusedStaticFilter && staticFilterCache->uniformBatch;
    if (!meshVisibility && !reusedStaticFilter && m_eligibleScratch.size() > 1) {
        const size_t firstMatHash = m_eligibleScratch[0].materialHash;
        const InxMaterial *firstMaterial = m_eligibleScratch[0].material;
        const VkBuffer firstVB = m_eligibleScratch[0].vertexBuf;
        const VkBuffer firstIB = m_eligibleScratch[0].indexBuf;
        const DrawCall &firstDraw = *m_eligibleScratch[0].dc;
        uniformBatch = true;
        const uint32_t firstIndexCount =
            m_eligibleScratch[0].indexCountClamp ? m_eligibleScratch[0].indexCountClamp : firstDraw.indexCount;
        for (size_t i = 1; i < m_eligibleScratch.size(); ++i) {
            const DrawCall &draw = *m_eligibleScratch[i].dc;
            const uint32_t drawIndexCount =
                m_eligibleScratch[i].indexCountClamp ? m_eligibleScratch[i].indexCountClamp : draw.indexCount;
            if (m_eligibleScratch[i].materialHash != firstMatHash || m_eligibleScratch[i].material != firstMaterial ||
                m_eligibleScratch[i].ParameterIdentity() != m_eligibleScratch[0].ParameterIdentity() ||
                m_eligibleScratch[i].vertexBuf != firstVB || m_eligibleScratch[i].indexBuf != firstIB ||
                m_eligibleScratch[i].indexFormat != m_eligibleScratch[0].indexFormat ||
                draw.indexStart != firstDraw.indexStart || drawIndexCount != firstIndexCount ||
                draw.vertexStart != firstDraw.vertexStart) {
                uniformBatch = false;
                break;
            }
        }
    }

    // is_sorted() early-out: O(N) comparison-only scan avoids the O(N log N)
    // std::sort when the eligible scratch is already in correct order from
    // a previous frame (common in stable scenes with static camera).
    const bool preserveOrder = sortMode.empty() || sortMode == "none" || sortMode == "preserve";
    // Transparent entries still need depth sorting even when they form one
    // instance batch. The sorted matrix stream determines blend order.
    const bool skipUniformBatchSort = uniformBatch && sortMode != "back_to_front";
    if (m_eligibleScratch.size() > 1 && !skipUniformBatchSort && !preserveOrder) {
        if (sortMode == "back_to_front") {
            SortSceneDrawsBackToFront(m_eligibleScratch, &SortableDrawCall::sortKey,
                                      [](const auto &entry) -> const DrawCall & { return *entry.dc; });
        } else {
            SortOpaqueDraws(meshVisibility != nullptr);
        }
    } // size() > 1

    if (!meshVisibility && !reusedStaticFilter && !selection && overrideMaterial.empty() &&
        sortMode != "back_to_front" && materialFilter != GraphMaterialFilter::DynamicMotion &&
        m_eligibleScratch.size() >= 256 &&
        std::all_of(m_eligibleScratch.begin(), m_eligibleScratch.end(), [](const SortableDrawCall &entry) {
            return entry.dc && entry.dc->isStatic && !entry.dc->skinBoneMatrices;
        })) {
        StaticFilteredListCache cache;
        cache.drawListActivation = m_drawListActivation;
        cache.materialPublicationGeneration = materialPublicationGeneration;
        cache.queueMin = queueMin;
        cache.queueMax = queueMax;
        cache.target = activePass.target;
        cache.materialFilter = materialFilter;
        cache.sortMode = sortMode;
        cache.drawSet = drawSet;
        cache.passTag = passTag;
        cache.draws = m_eligibleScratch;
        cache.sequenceKey = m_nextStaticFilteredSequenceKey++;
        if (m_nextStaticFilteredSequenceKey == 0)
            m_nextStaticFilteredSequenceKey = 1;
        staticFilteredSequenceKey = cache.sequenceKey;
        cache.uniformBatch = uniformBatch;
        constexpr size_t kMaximumStaticFilterCaches = 8;
        if (m_staticFilteredListCaches.size() == kMaximumStaticFilterCaches)
            m_staticFilteredListCaches.erase(m_staticFilteredListCaches.begin());
        m_staticFilteredListCaches.push_back(std::move(cache));
    }

#if INFERNUX_FRAME_PROFILE
    stageNow = Clock::now();
    m_drawSubMs[7] += std::chrono::duration<double, std::milli>(stageNow - stageStart).count();
    stageStart = stageNow;
#endif

    const size_t totalEligible = eligibleDraws.size();
    const bool hasDirect =
        !meshVisibility || std::any_of(eligibleDraws.begin(), eligibleDraws.end(),
                                       [](const auto &draw) { return draw.visibilityBatch == UINT32_MAX; });
    const uint32_t writeBase =
        hasDirect
            ? PrepareMeshInstanceStream(eligibleDraws, ShaderCompileTargetUsesInstanceAuxiliary(activePass.target),
                                        motionHistory, staticFilteredSequenceKey)
            : 0;

    // ---- Draw loop with instanced batching ----
    VkPipeline currentPipeline = VK_NULL_HANDLE;
    VkPipelineLayout currentLayout = VK_NULL_HANDLE;
    VkDescriptorSet currentDescriptorSet = VK_NULL_HANDLE;
    VkDescriptorSet currentGlobalsSet = VK_NULL_HANDLE;
    VkDescriptorSet currentBindlessSet = VK_NULL_HANDLE;
    InxMaterial *currentMaterialRaw = nullptr;
    VkBuffer currentVertexBuffer = VK_NULL_HANDLE;
    VkBuffer currentIndexBuffer = VK_NULL_HANDLE;
    MeshIndexFormat currentIndexFormat = MeshIndexFormat::UInt32;
    uint64_t issuedDraws = 0;
    auto *uploadReads = vk::SubmissionReadScope::Current(cmdBuf);

    // A recording borrows the existing pass entry. Rehashing the cache keeps
    // references stable, and invalidating pipelines drops both shortcuts.
    using MaterialNode = decltype(m_materialPassResolutionCache)::value_type;
    std::array<const MaterialNode *, 2> previousMaterials{};
    const auto recording = ++m_materialPassRecording;

    size_t materialResolveCalls = 0;
    size_t materialCacheHits = 0;
    size_t materialUpdateCalls = 0;

    const auto syncPersistentMaterialPassCache = [&]() {
        const uint64_t publicationGeneration = m_materialPipelineManager.GetPipelinePublicationGeneration();
        if (m_materialPassResolutionCacheGeneration == publicationGeneration)
            return;
        previousMaterials.fill(nullptr);
        ReleaseMaterialPassResolutionCache();
        m_materialPassResolutionCacheGeneration = publicationGeneration;
    };

    const auto programRequiresSet0Buffer = [](const ShaderProgram *prog) noexcept {
        if (!prog)
            return false;
        const auto &bindings = prog->GetDescriptorBindings();
        return std::any_of(bindings.begin(), bindings.end(), [](const MergedDescriptorBinding &binding) {
            return binding.set == 0 && binding.type == VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
        });
    };

    auto resolveMaterialPass = [&](const std::shared_ptr<InxMaterial> &owner, bool visibleInstances,
                                   MaterialRenderData *forward = nullptr) -> ResolvedMaterialPass {
        if (!owner)
            return {};

        if (!forward)
            forward = ResolveMeshMaterial(owner);
        if (!forward)
            return {};
        const MaterialPassPipelineDescriptor defaultForward =
            m_materialPipelineManager.GetDefaultPassPipelineDescriptor(ShaderCompileTarget::Forward);
        if (!visibleInstances && activePass == defaultForward) {
            return {m_materialPipelineManager.ResolveDefaultForwardPipeline(*forward),
                    forward->pipelineLayout,
                    forward->descriptorSet,
                    forward->shaderProgram,
                    programRequiresSet0Buffer(forward->shaderProgram.get()),
                    false};
        }

        auto program = ResolveMeshPassProgram(*forward, activePass.target, visibleInstances,
                                              owner->GetRenderState().alphaClipEnabled);
        if (!program)
            return {};
        MaterialPassRenderData *pass = m_materialPipelineManager.GetOrCreatePassRenderData(owner, program, activePass);
        if (!pass || !pass->isValid) {
            if (activePass.target == ShaderCompileTarget::Normal ||
                activePass.target == ShaderCompileTarget::BaseColor) {
                static std::unordered_set<std::string> reportedInvalidGeometryPipelines;
                const std::string diagnosticKey =
                    forward->programKey.stages.ToString() + "|" + ShaderCompileTargetName(activePass.target);
                if (reportedInvalidGeometryPipelines.insert(diagnosticKey).second) {
                    INXLOG_ERROR(ShaderCompileTargetName(activePass.target),
                                 " buffer draw skipped: failed to create the ",
                                 ShaderCompileTargetName(activePass.target), " material pipeline for '",
                                 forward->programKey.stages.ToString(), "'");
                }
            }
            return {};
        }
        return {pass->pipeline,
                pass->pipelineLayout,
                pass->descriptorSet,
                pass->shaderProgram,
                programRequiresSet0Buffer(pass->shaderProgram.get()),
                false};
    };

    const ResolvedMaterialPass invalidMaterialPass{};
    const auto activePassHash = MaterialPassPipelineDescriptorHash{}(activePass);
    const auto resolveCachedMaterialPass = [&](const std::shared_ptr<InxMaterial> &owner,
                                               bool visibleInstances) -> const ResolvedMaterialPass & {
        if (!owner)
            return invalidMaterialPass;

        syncPersistentMaterialPassCache();
        auto &previous = previousMaterials[visibleInstances];
        if (previous && previous->first.material == owner.get()) {
            ++materialCacheHits;
            return previous->second.resolved;
        }

        const MaterialPassResolutionCacheKey key{owner.get(), activePassHash, visibleInstances};
        auto it = m_materialPassResolutionCache.find(key);
        if (it != m_materialPassResolutionCache.end() && it->second.verifiedRecording == recording) {
            ++materialCacheHits;
            previous = &*it;
            return it->second.resolved;
        }

        // Passes share the material's forward descriptor. Use its live handle
        // for both liveness and texture publication checks on a cache hit.
        bool refresh = owner->IsPropertiesDirty();
        if (it != m_materialPassResolutionCache.end()) {
            auto &cached = it->second;
            if (!cached.owner.expired() && cached.pipeline == activePass && !owner->IsPipelineDirty()) {
                const auto *descriptor = m_materialPipelineManager.GetDescriptorManager().FindLiveDescriptorSet(
                    cached.resolved.descriptorSet);
                if (descriptor && descriptor->isValid && cached.descriptorLeaseId != 0 &&
                    cached.descriptorLeaseId == descriptor->descriptorLease.id) {
                    refresh = refresh || descriptor->NeedsTextureRefresh();
                    if (!refresh && owner->GetBuffers().empty()) {
                        ++materialCacheHits;
                        cached.resolved.descriptorVerifiedLive = true;
                        cached.verifiedRecording = recording;
                        previous = &*it;
                        return cached.resolved;
                    }
                }
            }
        }

        // Storage buffer allocations can change independently of material
        // versions. Check them before reusing a pass with an unchanged handle.
        MaterialRenderData *forward = nullptr;
        if (refresh || !owner->GetBuffers().empty()) {
            forward = ResolveMeshMaterial(owner);
            if (!forward)
                return invalidMaterialPass;
            materialUpdateCalls += refresh;
            syncPersistentMaterialPassCache();
            it = m_materialPassResolutionCache.find(key);
            if (it != m_materialPassResolutionCache.end()) {
                auto &cached = it->second;
                if (!cached.owner.expired() && cached.pipeline == activePass && !owner->IsPipelineDirty() &&
                    cached.resolved.descriptorSet == forward->descriptorSet && forward->materialDescSet &&
                    cached.descriptorLeaseId == forward->materialDescSet->descriptorLease.id) {
                    ++materialCacheHits;
                    cached.resolved.descriptorVerifiedLive = true;
                    cached.verifiedRecording = recording;
                    previous = &*it;
                    return cached.resolved;
                }
            }
        }

        ++materialResolveCalls;
        ResolvedMaterialPass resolved = resolveMaterialPass(owner, visibleInstances, forward);
        if (!resolved.IsValid())
            return invalidMaterialPass;
        syncPersistentMaterialPassCache();
        // Vulkan can reuse a retired handle for a different material between recordings.
        const auto *descriptor =
            m_materialPipelineManager.GetDescriptorManager().FindLiveDescriptorSet(resolved.descriptorSet);
        resolved.descriptorVerifiedLive = descriptor != nullptr;
        MaterialPassResolutionCacheEntry cached{owner, activePass, std::move(resolved), recording,
                                                descriptor ? descriptor->descriptorLease.id : 0};
        previous = &*m_materialPassResolutionCache.insert_or_assign(key, std::move(cached)).first;
        return previous->second.resolved;
    };

    // Instance preparation can replace the shared streams. Resolve their
    // revision now while keeping this view's camera UBO immutable.
    const VkDescriptorSet globalsDescSet =
        m_backend.Device().GetRhiDevice().Resolve(ResolveViewGlobalsBinding(viewGlobals));

    const auto previousPose = [&](size_t index) -> const RenderPoseBinding & {
        const auto &draw = *eligibleDraws[index].dc;
        // Ordinary transforms already have their history in the instance
        // stream. Device poses need a fresh lookup here because recording an
        // earlier batch can grow the history table and relocate its entries.
        if (!draw.devicePose.value || !motionHistory)
            return draw.devicePose;
        const auto *previous = motionHistory->Previous(draw.identity, draw.skinContinuity, draw.devicePose);
        return previous ? previous->devicePose : draw.devicePose;
    };
    const auto samePoseSources = [&](size_t first, size_t second) {
        return PoseAllocations(eligibleDraws[first].dc->devicePose, previousPose(first)) ==
               PoseAllocations(eligibleDraws[second].dc->devicePose, previousPose(second));
    };

    // Batch accumulation: consecutive entries sharing (pipeline, descriptorSet, VB, IB, submesh) are
    // emitted as a single vkCmdDrawIndexed with instanceCount > 1.
    const bool allowBatching = (sortMode != "back_to_front" && sortMode != "preserve");

    size_t batchFirstInstance = 0;
    uint32_t batchInstanceCount = 0;
    uint32_t batchIndexStart = 0;
    uint32_t batchIndexCount = 0;
    int32_t batchVertexStart = 0;
    VkPipelineLayout batchPipelineLayout = VK_NULL_HANDLE;
    bool batchUsesPushConstants = false;

    // All indirect draws in this view share the same two frame buffers.
    // Resolve once, after instance preparation has finished replacing streams.
    VkBuffer visibleInstances = VK_NULL_HANDLE;
    VkBuffer indirectArguments = VK_NULL_HANDLE;
    VkDescriptorSet visibleGlobals = VK_NULL_HANDLE;
    auto emitBatch = [&]() {
        if (batchInstanceCount == 0)
            return;
        // Push constants: model matrix for vertex shader (normalMat computed in shader from SSBO model)
        struct PushConstants
        {
            glm::mat4 model;
            glm::mat4 normalMat;
        };
        if (batchUsesPushConstants) {
            const PushConstants pushData{eligibleDraws[batchFirstInstance].dc->worldMatrix, glm::mat4(1.0f)};
            vkCmdPushConstants(cmdBuf, batchPipelineLayout, VK_SHADER_STAGE_VERTEX_BIT, 0, sizeof(PushConstants),
                               &pushData);
        }
        const auto &first = eligibleDraws[batchFirstInstance];
        const bool indirect = first.visibilityBatch != UINT32_MAX;
        if (indirect) {
            const auto &gpu = *meshVisibility->active;
            if (!visibleInstances) {
                auto &device = m_backend.Device().GetRhiDevice();
                visibleInstances = device.Resolve(gpu.VisibleInstances());
                indirectArguments = device.Resolve(gpu.Arguments());
            }
            const VkDeviceSize offset = gpu.VisibleByteOffset(first.visibilityBatch);
            // The visible-instance stream follows the mesh stream. When both
            // change, record them together without changing either byte offset.
            static_assert(MeshVisibleInstanceBuffer == 1);
            const uint32_t firstBinding = first.vertexBuf == currentVertexBuffer ? 1u : 0u;
            const VkBuffer buffers[] = {first.vertexBuf, visibleInstances};
            const VkDeviceSize offsets[] = {0, offset};
            vkCmdBindVertexBuffers(cmdBuf, firstBinding, 2 - firstBinding, buffers + firstBinding,
                                   offsets + firstBinding);
            currentVertexBuffer = first.vertexBuf;
            vkCmdDrawIndexedIndirect(cmdBuf, indirectArguments,
                                     VkDeviceSize(first.visibilityBatch) * SceneMeshVisibilityFrame::ArgumentStride, 1,
                                     SceneMeshVisibilityFrame::ArgumentStride);
            vk::RenderStatisticsScope::Draw(cmdBuf, 1);
            if (vk::RenderStatisticsScope::Current(cmdBuf))
                meshVisibility->submittedBatches.push_back(first.visibilityBatch);
        } else {
            vkCmdDrawIndexed(cmdBuf, batchIndexCount, batchInstanceCount, batchIndexStart, batchVertexStart,
                             writeBase + static_cast<uint32_t>(batchFirstInstance));
            vk::RenderStatisticsScope::MeshDraw(cmdBuf, batchIndexCount, batchInstanceCount);
        }
        if (motionHistory) {
            if (indirect) {
                recordIndirectMotion(first.visibilityFirst,
                                     meshVisibility->plan.batches[first.visibilityBatch].instanceCount);
            } else {
                for (size_t index = batchFirstInstance; index < batchFirstInstance + batchInstanceCount; ++index) {
                    const auto &draw = *eligibleDraws[index].dc;
                    motionHistory->Record(draw.identity, draw.worldMatrix, draw.skinBoneMatrices, draw.skinContinuity,
                                          draw.devicePose);
                }
            }
        }
        issuedDraws += batchInstanceCount;
#if INFERNUX_FRAME_PROFILE
        ++m_drawFilteredActualDraws;
#endif
        batchInstanceCount = 0;
    };

    for (size_t idx = 0; idx < totalEligible; ++idx) {
        const auto &entry = eligibleDraws[idx];
        const bool indirect = entry.visibilityBatch != UINT32_MAX;
        const DrawCall &dc = *entry.dc;
        // A stale-lease clamp draws the leased buffer's complete previous
        // geometry instead of this frame's not-yet-published range.
        const uint32_t effectiveIndexCount = entry.indexCountClamp ? entry.indexCountClamp : dc.indexCount;

        // Once a batch has established valid Vulkan state, subsequent
        // consecutive instances with the same material/mesh can extend it
        // without repeating material-pipeline and descriptor validation.
        if (!indirect && batchInstanceCount > 0 && eligibleDraws[batchFirstInstance].visibilityBatch == UINT32_MAX) {
            const DrawCall &batchFirst = *eligibleDraws[batchFirstInstance].dc;
            const bool batchingAllowed =
                allowBatching || (batchFirst.allowTransparentInstancing && dc.allowTransparentInstancing);
            if (batchingAllowed && samePoseSources(batchFirstInstance, idx) && entry.material == currentMaterialRaw &&
                entry.vertexBuf == currentVertexBuffer &&
                entry.ParameterIdentity() == eligibleDraws[batchFirstInstance].ParameterIdentity() &&
                entry.indexBuf == currentIndexBuffer && dc.indexStart == batchIndexStart &&
                entry.indexFormat == currentIndexFormat && effectiveIndexCount == batchIndexCount &&
                dc.vertexStart == batchVertexStart) {
                ++batchInstanceCount;
                continue;
            }
        }

        // Material already resolved in filter loop — use directly without
        // incrementing a shared_ptr reference count for every instance.
        const std::shared_ptr<InxMaterial> *matOwner = entry.materialOwner;
        InxMaterial *matRaw = matOwner->get();
        const auto &resolved = resolveCachedMaterialPass(*matOwner, indirect);
        // Missing authored materials use the default at extraction. A rejected
        // explicit program retains its own accepted publication or suspends;
        // substituting another shader here breaks all-pass coverage and ABI.
        const bool dedicatedMaterial = skyboxPass || RenderDomainRequiresDedicatedMaterial(dc.identity.domain);
        if (!resolved.IsValid()) {
            emitBatch();
            continue;
        }

        // The cached pass has already resolved pending textures. A default
        // white descriptor is Vulkan-valid but is not the requested icon alpha
        // mask. Dedicated draws stay unpublished on both pending and failed
        // first publication; an existing complete descriptor remains visible
        // during hot replacement.
        if (dedicatedMaterial &&
            m_materialPipelineManager.HasUnresolvedExplicitTextureProperties(matRaw->GetMaterialKey())) {
            emitBatch();
            continue;
        }

        VkDescriptorSet descriptorSet = resolved.descriptorSet;
        bool descriptorVerifiedLive = resolved.descriptorVerifiedLive;
        if (entry.ParameterIdentity() && matRaw == entry.material) {
            MaterialDescriptorSet *rendererDescriptor =
                m_materialPipelineManager.GetDescriptorManager().GetOrCreateRendererDescriptorSet(
                    *matRaw, *resolved.program, *entry.parameters);
            if (!rendererDescriptor || !rendererDescriptor->isValid ||
                rendererDescriptor->descriptorSet == VK_NULL_HANDLE) {
                emitBatch();
                continue;
            }
            descriptorSet = rendererDescriptor->descriptorSet;
            descriptorVerifiedLive = false;
        }

        VkPipeline pipeline = resolved.pipeline;
        VkPipelineLayout pipelineLayout = resolved.layout;
        if (dc.devicePose.value && !resolved.program->UsesDevicePoseABI()) {
            if (m_reportedPosePrograms.insert(resolved.program->GetShaderId()).second)
                INXLOG_ERROR("Material '", matRaw->GetName(),
                             "' has no resident model/bounds vertex contract; this draw is suspended");
            emitBatch();
            continue;
        }
        VkDescriptorSet poseGlobals = globalsDescSet;
        if (dc.devicePose.value) {
            poseGlobals = ResolvePoseGlobalsBinding(globalsDescSet, dc.devicePose, previousPose(idx),
                                                    indirect ? meshVisibility->active : nullptr);
        } else if (indirect) {
            if (!visibleGlobals)
                visibleGlobals = ResolvePoseGlobalsBinding(globalsDescSet, {}, {}, meshVisibility->active);
            poseGlobals = visibleGlobals;
        }

        if (resolved.requiresMaterialBuffer &&
            !m_materialPipelineManager.GetDescriptorManager().IsDescriptorSetComplete(descriptorSet)) {
            emitBatch();
            continue;
        }

        if (descriptorSet == VK_NULL_HANDLE) {
            static int warnCount = 0;
            if (warnCount++ < 10) {
                INXLOG_WARN("[DrawSceneFiltered] descriptorSet=NULL for material '", matRaw->GetName(),
                            "' queue=", matRaw->GetRenderQueue(),
                            " pipeline=", (pipeline != VK_NULL_HANDLE ? "OK" : "NULL"), " vert='",
                            matRaw->GetVertShaderName(), "' frag='", matRaw->GetFragShaderName(), "'");
            }
            emitBatch();
            continue;
        }

        // The raw handles are backed by the active draw-list lease (or the
        // function-local fallback lease) for this entire command recording.
        if (entry.vertexBuf == VK_NULL_HANDLE || entry.indexBuf == VK_NULL_HANDLE) {
            emitBatch();
            continue;
        }

        const VkBuffer vb = entry.vertexBuf;

        // Check if this entry can extend the current batch. Transparent
        // instancing is opt-in so normal alpha surfaces retain per-object draws.
        bool canExtendBatch = false;
        if (!indirect && batchInstanceCount > 0 && eligibleDraws[batchFirstInstance].visibilityBatch == UINT32_MAX) {
            const DrawCall &batchFirst = *eligibleDraws[batchFirstInstance].dc;
            const bool batchingAllowed =
                allowBatching || (batchFirst.allowTransparentInstancing && dc.allowTransparentInstancing);
            canExtendBatch = batchingAllowed && samePoseSources(batchFirstInstance, idx) &&
                             pipeline == currentPipeline && descriptorSet == currentDescriptorSet &&
                             matRaw == currentMaterialRaw && vb == currentVertexBuffer &&
                             entry.ParameterIdentity() == eligibleDraws[batchFirstInstance].ParameterIdentity() &&
                             entry.indexBuf == currentIndexBuffer && dc.indexStart == batchIndexStart &&
                             entry.indexFormat == currentIndexFormat && effectiveIndexCount == batchIndexCount &&
                             dc.vertexStart == batchVertexStart;
        }

        if (canExtendBatch) {
            ++batchInstanceCount;
            continue;
        }

        // Emit previous batch before changing state
        emitBatch();

        // ---- Bind new state ----
        if (pipeline != currentPipeline) {
            vk::RenderStatisticsScope::BindGraphicsPipeline(cmdBuf, pipeline);
            currentPipeline = pipeline;
        }

        if (matRaw != currentMaterialRaw) {
            currentMaterialRaw = matRaw;
            currentDescriptorSet = VK_NULL_HANDLE;
        }

        const ShaderProgram *program = resolved.program.get();
        ShaderProgramPublication refreshedProgram;
        if (descriptorSet != currentDescriptorSet || pipelineLayout != currentLayout) {
            if (!descriptorVerifiedLive && !m_materialPipelineManager.IsDescriptorSetLive(descriptorSet)) {
                static int staleSet0WarnCount = 0;
                if (staleSet0WarnCount++ < 32) {
                    const uint64_t rawHandle = static_cast<uint64_t>(reinterpret_cast<uintptr_t>(descriptorSet));
                    INXLOG_WARN("[DrawSceneFiltered] stale set0 descriptor before bind: 0x", rawHandle, " mat='",
                                matRaw->GetMaterialKey(), "' name='", matRaw->GetName(),
                                "' -- forcing pipeline refresh");
                }

                auto refreshed = resolveMaterialPass(*matOwner, indirect);
                if (refreshed.IsValid()) {
                    pipeline = refreshed.pipeline;
                    pipelineLayout = refreshed.layout;
                    descriptorSet = refreshed.descriptorSet;
                    refreshedProgram = std::move(refreshed.program);
                    program = refreshedProgram.get();
                    if (pipeline != currentPipeline) {
                        vk::RenderStatisticsScope::BindGraphicsPipeline(cmdBuf, pipeline);
                        currentPipeline = pipeline;
                    }
                }

                if (descriptorSet == VK_NULL_HANDLE || !m_materialPipelineManager.IsDescriptorSetLive(descriptorSet)) {
                    emitBatch();
                    continue;
                }
            }

            VkDescriptorSet bindlessSet = VK_NULL_HANDLE;
            if (program->UsesBindlessTextureABI()) {
                auto &rhiDevice = m_backend.Device().GetRhiDevice();
                const auto bindlessBinding = rhiDevice.GetBindlessTextureTableBinding();
                bindlessSet = rhiDevice.Resolve(bindlessBinding.group);
                if (bindlessSet == VK_NULL_HANDLE) {
                    static int missingBindlessSetErrorCount = 0;
                    if (missingBindlessSetErrorCount++ < 8) {
                        INXLOG_ERROR("Bindless material draw skipped because the device-global texture table is "
                                     "unavailable (material='",
                                     matRaw->GetMaterialKey(), "')");
                    }
                    currentDescriptorSet = VK_NULL_HANDLE;
                    currentLayout = VK_NULL_HANDLE;
                    continue;
                }
                // Each material reads its own textures even when the device
                // table stays bound across multiple draws.
                const auto *indices =
                    m_materialPipelineManager.GetDescriptorManager().GetBindlessTextureIndices(descriptorSet);
                rhiDevice.MarkBindlessTexturesUsed(indices && !indices->empty() ? indices->data() : nullptr,
                                                   indices ? indices->size() : 0);
            }

            // On a layout switch bind only the contiguous declared prefix.
            // Sparse shaders bind their remaining sets separately.
            const bool layoutChanged = currentLayout != pipelineLayout;
            const bool bindView = layoutChanged && program->HasDeclaredDescriptorSet(1);
            const bool bindGlobals = bindView && program->HasDeclaredDescriptorSet(2);
            const bool bindTable = bindlessSet && (layoutChanged || bindlessSet != currentBindlessSet);
            const std::array sets = {descriptorSet, perViewDescriptorSet, poseGlobals, bindlessSet};
            const uint32_t count = bindGlobals ? (bindTable ? 4u : 3u) : (bindView ? 2u : 1u);
            vkdebug::CmdBindDescriptorSetsTracked("VkCoreDraw.DrawSceneFiltered.Material", cmdBuf,
                                                  VK_PIPELINE_BIND_POINT_GRAPHICS, pipelineLayout, 0, count,
                                                  sets.data(), 0, nullptr);
            if (bindTable && !bindGlobals) {
                vkdebug::CmdBindDescriptorSetsTracked("VkCoreDraw.DrawSceneFiltered.BindlessTextures", cmdBuf,
                                                      VK_PIPELINE_BIND_POINT_GRAPHICS, pipelineLayout,
                                                      ShaderProgram::BindlessTextureSet, 1, &bindlessSet, 0, nullptr);
            }
            if (layoutChanged)
                currentGlobalsSet = bindGlobals ? poseGlobals : VK_NULL_HANDLE;
            currentBindlessSet = bindlessSet;
            currentDescriptorSet = descriptorSet;
            currentLayout = pipelineLayout;
        }

        if (currentGlobalsSet != poseGlobals && program->HasDeclaredDescriptorSet(2)) {
            vkdebug::CmdBindDescriptorSetsTracked("VkCoreDraw.DrawSceneFiltered.Set2", cmdBuf,
                                                  VK_PIPELINE_BIND_POINT_GRAPHICS, pipelineLayout, 2, 1, &poseGlobals,
                                                  0, nullptr);
            currentGlobalsSet = poseGlobals;
        }

        if (vb != currentVertexBuffer) {
            if (uploadReads)
                uploadReads->Add(entry.vertexUpload, VK_PIPELINE_STAGE_VERTEX_INPUT_BIT);
            if (!indirect) {
                const VkDeviceSize offset = 0;
                vkCmdBindVertexBuffers(cmdBuf, 0, 1, &vb, &offset);
                currentVertexBuffer = vb;
            }
        }
        if (entry.indexBuf != currentIndexBuffer || entry.indexFormat != currentIndexFormat) {
            if (uploadReads)
                uploadReads->Add(entry.indexUpload, VK_PIPELINE_STAGE_VERTEX_INPUT_BIT);
            vkCmdBindIndexBuffer(cmdBuf, entry.indexBuf, 0, ToVkMeshIndexType(entry.indexFormat));
            currentIndexBuffer = entry.indexBuf;
            currentIndexFormat = entry.indexFormat;
        }

        // Start new batch
        batchFirstInstance = idx;
        batchInstanceCount = 1;
        batchIndexStart = dc.indexStart;
        batchIndexCount = effectiveIndexCount;
        batchVertexStart = dc.vertexStart;
        batchPipelineLayout = pipelineLayout;
        batchUsesPushConstants = program->HasVertexPushConstants();
        if (uniformBatch && allowBatching) {
            batchInstanceCount = static_cast<uint32_t>(totalEligible);
            break;
        }
    }

    // Flush final batch
    emitBatch();

    if (skyboxPass) {
        static int s_skyboxDiagCount = 0;
        if (s_skyboxDiagCount < 8) {
            INXLOG_DEBUG("[DrawSceneFiltered] SkyboxPass candidates=", filterCandidateCount,
                         " eligible=", totalEligible, " materialResolve=", materialResolveCalls,
                         " materialCacheHits=", materialCacheHits, " materialUpdates=", materialUpdateCalls,
                         " issued=", issuedDraws);
            ++s_skyboxDiagCount;
        }
    }

#if INFERNUX_FRAME_PROFILE
    stageNow = Clock::now();
    m_drawSubMs[8] += std::chrono::duration<double, std::milli>(stageNow - stageStart).count();
    m_drawSubMs[5] += std::chrono::duration<double, std::milli>(stageNow - totalStart).count();
    m_drawSceneFilteredIssued += issuedDraws;
#endif
}

// ============================================================================
// Shadow Caster Draw — renders shadow-casting objects with shadow pipeline
// ============================================================================

// ============================================================================
// Per-View Descriptor Set (set 1) — multi-camera shadow isolation
// ============================================================================

bool InxVkCoreModular::CreatePerViewDescriptorResources()
{
    auto &device = m_backend.Device().GetRhiDevice();
    m_perViewBindingLayout = device.CreateBindingLayout(SceneShaderViewLayout());
    if (!m_perViewBindingLayout.IsValid()) {
        INXLOG_ERROR("Failed to create per-view descriptor set layout");
        return false;
    }
    m_perViewDescSetLayout = device.Resolve(m_perViewBindingLayout);
    ShaderProgram::SetPerViewDescSetLayout(m_perViewDescSetLayout);

    INXLOG_INFO("Created per-view descriptor set layout (multi-camera shadow)");
    return true;
}

void InxVkCoreModular::DestroyPerViewDescriptorResources()
{
    if (!m_perViewBindingLayout.IsValid())
        return;
    ShaderProgram::SetPerViewDescSetLayout(VK_NULL_HANDLE);
    m_backend.Device().GetRhiDevice().Release(m_perViewBindingLayout);
    m_perViewBindingLayout = {};
    m_perViewDescSetLayout = VK_NULL_HANDLE;
}

vk::DescriptorLease InxVkCoreModular::AllocatePerViewDescriptorLease()
{
    if (m_perViewDescSetLayout == VK_NULL_HANDLE) {
        INXLOG_ERROR("Per-view descriptor resources not initialized");
        return {};
    }

    auto lease = m_backend.Device().GetRhiDevice().GetDescriptorManager().Allocate(m_perViewDescSetLayout,
                                                                                   vk::DescriptorArena::ViewPersistent);
    if (!lease.IsValid()) {
        INXLOG_ERROR("Failed to allocate per-view descriptor set");
        return {};
    }

    // Initialize with default (white) texture so shaders don't sample garbage
    ClearPerViewShadowMap(lease.set);
    UpdatePerViewSunShadowMask(lease.set, VK_NULL_HANDLE);

    return lease;
}

void InxVkCoreModular::UpdatePerViewShadowMap(VkDescriptorSet perViewDescSet, VkImageView shadowView,
                                              VkSampler shadowSampler, VkImageLayout imageLayout)
{
    if (perViewDescSet == VK_NULL_HANDLE || shadowView == VK_NULL_HANDLE || shadowSampler == VK_NULL_HANDLE)
        return;

    VkDescriptorImageInfo imageInfo{};
    imageInfo.imageLayout = imageLayout;
    imageInfo.imageView = shadowView;
    imageInfo.sampler = shadowSampler;

    std::array<VkWriteDescriptorSet, 2> writes{};
    for (uint32_t index = 0; index < writes.size(); ++index) {
        auto &write = writes[index];
        write.sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
        write.dstSet = perViewDescSet;
        write.dstBinding = index == 0 ? 0 : 6;
        write.descriptorCount = 1;
        write.descriptorType = index == 0 ? VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE : VK_DESCRIPTOR_TYPE_SAMPLER;
        write.pImageInfo = &imageInfo;
    }
    vkUpdateDescriptorSets(GetDevice(), static_cast<uint32_t>(writes.size()), writes.data(), 0, nullptr);
}

void InxVkCoreModular::ClearPerViewShadowMap(VkDescriptorSet perViewDescSet)
{
    if (perViewDescSet == VK_NULL_HANDLE)
        return;

    // Use default white texture so depth comparison = 1.0 → fully lit (no shadow)
    auto &descMgr = m_materialPipelineManager.GetDescriptorManager();
    VkImageView defaultView = descMgr.GetDefaultImageView();
    VkSampler defaultSampler = descMgr.GetDefaultSampler();

    if (defaultView == VK_NULL_HANDLE || defaultSampler == VK_NULL_HANDLE) {
        INXLOG_WARN("ClearPerViewShadowMap: default texture not available");
        return;
    }

    UpdatePerViewShadowMap(perViewDescSet, defaultView, defaultSampler, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL);
}

void InxVkCoreModular::UpdatePerViewSunShadowMask(VkDescriptorSet perViewDescSet, VkImageView maskView)
{
    if (perViewDescSet == VK_NULL_HANDLE)
        return;
    if (maskView == VK_NULL_HANDLE)
        maskView = m_materialPipelineManager.GetDescriptorManager().GetDefaultImageView();
    if (maskView == VK_NULL_HANDLE)
        return;
    VkDescriptorImageInfo imageInfo{};
    imageInfo.imageLayout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;
    imageInfo.imageView = maskView;
    VkWriteDescriptorSet write{};
    write.sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
    write.dstSet = perViewDescSet;
    write.dstBinding = 8;
    write.descriptorCount = 1;
    write.descriptorType = VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE;
    write.pImageInfo = &imageInfo;
    vkUpdateDescriptorSets(GetDevice(), 1, &write, 0, nullptr);
}

void InxVkCoreModular::UpdatePerViewForwardPlusBuffers(VkDescriptorSet perViewDescSet,
                                                       rhi::BufferHandle canonicalLights, uint64_t canonicalBytes,
                                                       rhi::BufferHandle tileHeaders, uint64_t tileHeaderBytes,
                                                       rhi::BufferHandle tileLightMasks, uint64_t tileLightMaskBytes,
                                                       rhi::BufferHandle lightingUbo, uint64_t lightingUboBytes)
{
    if (perViewDescSet == VK_NULL_HANDLE || canonicalBytes == 0 || tileHeaderBytes == 0 || tileLightMaskBytes == 0)
        return;

    auto &rhiDevice = m_backend.Device().GetRhiDevice();
    const std::array<VkDescriptorBufferInfo, 3> infos = {{
        {rhiDevice.Resolve(canonicalLights), 0, canonicalBytes},
        {rhiDevice.Resolve(tileHeaders), 0, tileHeaderBytes},
        {rhiDevice.Resolve(tileLightMasks), 0, tileLightMaskBytes},
    }};
    if (std::any_of(infos.begin(), infos.end(), [](const auto &info) { return info.buffer == VK_NULL_HANDLE; }))
        return;

    std::array<VkWriteDescriptorSet, 4> writes{};
    uint32_t writeCount = 0;
    for (uint32_t index = 0; index < infos.size(); ++index) {
        auto &write = writes[writeCount++];
        write.sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
        write.dstSet = perViewDescSet;
        write.dstBinding = index + 1u;
        write.descriptorCount = 1;
        write.descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
        write.pBufferInfo = &infos[index];
    }
    VkDescriptorBufferInfo lightingInfo{};
    if (lightingUbo.IsValid() && lightingUboBytes > 0) {
        lightingInfo = {rhiDevice.Resolve(lightingUbo), 0, lightingUboBytes};
        if (lightingInfo.buffer != VK_NULL_HANDLE) {
            auto &write = writes[writeCount++];
            write.sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
            write.dstSet = perViewDescSet;
            write.dstBinding = 4;
            write.descriptorCount = 1;
            write.descriptorType = VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER;
            write.pBufferInfo = &lightingInfo;
        }
    }
    vkUpdateDescriptorSets(GetDevice(), writeCount, writes.data(), 0, nullptr);
}

void InxVkCoreModular::UpdatePerViewLightingBuffer(VkDescriptorSet perViewDescSet, VkBuffer lightingUbo,
                                                   uint64_t lightingUboBytes)
{
    if (perViewDescSet == VK_NULL_HANDLE || lightingUbo == VK_NULL_HANDLE || lightingUboBytes == 0)
        return;
    VkDescriptorBufferInfo info{lightingUbo, 0, lightingUboBytes};
    VkWriteDescriptorSet write{};
    write.sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
    write.dstSet = perViewDescSet;
    write.dstBinding = 4;
    write.descriptorCount = 1;
    write.descriptorType = VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER;
    write.pBufferInfo = &info;
    vkUpdateDescriptorSets(GetDevice(), 1, &write, 0, nullptr);
}

void InxVkCoreModular::UpdatePerViewCameraBuffer(VkDescriptorSet perViewDescSet, VkBuffer cameraUbo,
                                                 uint64_t cameraUboBytes)
{
    if (perViewDescSet == VK_NULL_HANDLE || cameraUbo == VK_NULL_HANDLE || cameraUboBytes == 0)
        return;
    VkDescriptorBufferInfo info{cameraUbo, 0, cameraUboBytes};
    VkWriteDescriptorSet write{};
    write.sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
    write.dstSet = perViewDescSet;
    write.dstBinding = 5;
    write.descriptorCount = 1;
    write.descriptorType = VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER;
    write.pBufferInfo = &info;
    vkUpdateDescriptorSets(GetDevice(), 1, &write, 0, nullptr);
}

} // namespace infernux
