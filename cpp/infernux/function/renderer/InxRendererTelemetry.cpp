#include "GameScreenOutputs.h"
#include "InxRenderer.h"
#include "SceneRenderGraph.h"
#include "ScriptableRenderContext.h"
#include "gui/InxGUI.h"
#include "host/RendererBackendHost.h"
#include "particle/ParticleGpuSystemManager.h"
#include <algorithm>
#include <function/scene/LightingData.h>
#include <function/scene/SceneManager.h>
#include <numeric>

namespace infernux
{
RendererFrameTelemetrySnapshot InxRenderer::GetFrameTelemetrySnapshot()
{
    RendererFrameTelemetrySnapshot snapshot;
    const auto countShadowCasters = [](const std::vector<DrawCall> &drawCalls) {
        return static_cast<size_t>(std::count_if(drawCalls.begin(), drawCalls.end(),
                                                 [](const DrawCall &drawCall) { return drawCall.castsShadows; }));
    };
    snapshot.frame = m_frameCount;
    snapshot.viewScheduleBuildCount = m_viewScheduleBuildCount;
    snapshot.shaderBuild = GetShaderBuildStatistics();
    snapshot.sceneTemporalDiscontinuityRevision = m_observedSceneTemporalDiscontinuityRevision;
    snapshot.temporalHistoryInvalidationCount = m_temporalHistoryInvalidationCount;
    snapshot.sceneViewVisible = m_sceneViewVisible;
    snapshot.gameCameraEnabled = m_gameCameraEnabled;
    const auto &gameCameras = FindGameCamerasCached();
    const auto findGameGraph = [this](uint64_t cameraId) -> const SceneRenderGraph * {
        const auto found = m_gameRenderGraphs.find(cameraId);
        return found == m_gameRenderGraphs.end() ? nullptr : found->second.get();
    };
    snapshot.gameCameraAvailable = !gameCameras.empty();
    snapshot.gameCameraCount = gameCameras.size();
    snapshot.gameCameraIds.reserve(gameCameras.size());
    snapshot.gameRenderViewIds.reserve(gameCameras.size());
    for (const auto *camera : gameCameras) {
        snapshot.gameCameraIds.push_back(camera->cameraId);
        if (const auto *graph = findGameGraph(camera->cameraId))
            snapshot.gameRenderViewIds.push_back(graph->GetRenderViewContext().id);
    }
    snapshot.sceneTargetReady = m_sceneRenderTarget && m_sceneRenderTarget->IsReady();
    snapshot.gameTargetReady = m_gameRenderTarget && m_gameRenderTarget->IsReady();
    if (m_sceneRenderTarget) {
        snapshot.sceneTargetWidth = m_sceneRenderTarget->GetWidth();
        snapshot.sceneTargetHeight = m_sceneRenderTarget->GetHeight();
    }
    if (m_gameRenderTarget) {
        snapshot.gameTargetWidth = m_gameRenderTarget->GetWidth();
        snapshot.gameTargetHeight = m_gameRenderTarget->GetHeight();
    }
    if (m_sceneRenderGraph) {
        snapshot.sceneRenderViewId = m_sceneRenderGraph->GetRenderViewContext().id;
        snapshot.sceneTemporalHistoryCount = m_sceneRenderGraph->GetTemporalHistoryCount();
        snapshot.sceneValidTemporalHistoryCount = m_sceneRenderGraph->GetValidTemporalHistoryCount();
        snapshot.sceneTemporalSampleIndex = m_sceneRenderGraph->GetTemporalSampleIndex();
        snapshot.sceneRenderGraphName = m_sceneRenderGraph->GetGraphName();
        snapshot.sceneRenderGraphExecutionCount = m_sceneRenderGraph->GetExecutionCount();
        snapshot.sceneRenderGraphCurrentExecuted = m_sceneRenderGraph->HasExecutedCurrentGraph();
        snapshot.sceneRenderGraphPassNames = m_sceneRenderGraph->GetExecutedPassNames();
        snapshot.sceneRenderGraphDebug = m_sceneRenderGraph->GetDebugString();
        snapshot.sceneShadowViewCount = m_sceneRenderGraph->GetCameraShadowViewCount();
        snapshot.sceneShadowAssignmentCount = m_sceneRenderGraph->GetCameraShadowAssignmentCount();
        snapshot.sceneShadowResourceIdentity = m_sceneRenderGraph->GetShadowResourceIdentity();
        if (m_sceneRenderGraph->HasCachedDrawCalls())
            snapshot.sceneDrawCallCount = m_sceneRenderGraph->GetCachedDrawCalls().size();
        if (m_sceneRenderGraph->HasCachedShadowDrawCalls())
            snapshot.sceneShadowDrawCallCount = countShadowCasters(m_sceneRenderGraph->GetCachedShadowDrawCalls());
    }
    if (m_gameRenderGraph) {
        snapshot.gameRenderViewId = m_gameRenderGraph->GetRenderViewContext().id;
        snapshot.gameTemporalHistoryCount = m_gameRenderGraph->GetTemporalHistoryCount();
        snapshot.gameValidTemporalHistoryCount = m_gameRenderGraph->GetValidTemporalHistoryCount();
        snapshot.gameTemporalSampleIndex = m_gameRenderGraph->GetTemporalSampleIndex();
        snapshot.gameRenderGraphName = m_gameRenderGraph->GetGraphName();
        snapshot.gameRenderGraphExecutionCount = m_gameRenderGraph->GetExecutionCount();
        snapshot.gameRenderGraphCurrentExecuted = m_gameRenderGraph->HasExecutedCurrentGraph();
        snapshot.gameRenderGraphPassNames = m_gameRenderGraph->GetExecutedPassNames();
        snapshot.gameRenderGraphDebug = m_gameRenderGraph->GetDebugString();
        const auto transition = m_gameLightingTransitions.find(m_gameRenderGraph->GetCachedCameraView().cameraId);
        if (transition != m_gameLightingTransitions.end() && transition->second.graph)
            snapshot.gameRenderGraphDebug += "\nPending lighting graph:\n" + transition->second.graph->GetDebugString();
        snapshot.gameShadowViewCount = m_gameRenderGraph->GetCameraShadowViewCount();
        snapshot.gameShadowAssignmentCount = m_gameRenderGraph->GetCameraShadowAssignmentCount();
        snapshot.gameShadowResourceIdentity = m_gameRenderGraph->GetShadowResourceIdentity();
        if (m_gameRenderGraph->HasCachedDrawCalls())
            snapshot.gameDrawCallCount = m_gameRenderGraph->GetCachedDrawCalls().size();
        if (m_gameRenderGraph->HasCachedShadowDrawCalls())
            snapshot.gameShadowDrawCallCount = countShadowCasters(m_gameRenderGraph->GetCachedShadowDrawCalls());
    }
    if (gameCameras.size() > 1) {
        snapshot.gameTemporalHistoryCount = 0;
        snapshot.gameValidTemporalHistoryCount = 0;
        snapshot.gameDrawCallCount = 0;
        snapshot.gameShadowDrawCallCount = 0;
        snapshot.gameShadowViewCount = 0;
        snapshot.gameShadowAssignmentCount = 0;
        for (const auto *camera : gameCameras) {
            const auto *graph = findGameGraph(camera->cameraId);
            if (!graph)
                continue;
            snapshot.gameTemporalHistoryCount += graph->GetTemporalHistoryCount();
            snapshot.gameValidTemporalHistoryCount += graph->GetValidTemporalHistoryCount();
            snapshot.gameShadowViewCount += graph->GetCameraShadowViewCount();
            snapshot.gameShadowAssignmentCount += graph->GetCameraShadowAssignmentCount();
            if (graph->HasCachedDrawCalls())
                snapshot.gameDrawCallCount += graph->GetCachedDrawCalls().size();
            if (graph->HasCachedShadowDrawCalls())
                snapshot.gameShadowDrawCallCount += countShadowCasters(graph->GetCachedShadowDrawCalls());
        }
    }
    if (m_vkCore) {
        snapshot.lightCount = m_vkCore->GetLightCollector().GetTotalLightCount();
        const FrameSubmissionTelemetry &submission = m_vkCore->GetFrameSubmissionTelemetry();
        snapshot.submissionGeneration = submission.generation;
        snapshot.submissionComputeQueueIndependent = submission.computeQueueIndependent;
        snapshot.submissionTransferQueueIndependent = submission.transferQueueIndependent;
        snapshot.submissionAsyncComputeActive = submission.asyncComputeActive;
        snapshot.submissionParallelComputeGraphics = submission.parallelComputeGraphics;
        snapshot.submissionBatchCount = submission.batchCount;
        snapshot.submissionGraphicsBatchCount = submission.graphicsBatchCount;
        snapshot.submissionComputeBatchCount = submission.computeBatchCount;
        snapshot.submissionTransferBatchCount = submission.transferBatchCount;
        snapshot.submissionCrossQueueDependencyCount = submission.crossQueueDependencyCount;
        snapshot.submissionUnorderedComputeGraphicsPairCount = submission.unorderedComputeGraphicsPairCount;
        snapshot.submissionResidentComputeWriteSerial = submission.residentComputeWriteSerial;
        snapshot.submissionLatestBackgroundComputeSerial = submission.latestBackgroundComputeSerial;
        snapshot.submissionResidentComputeWaitPending = submission.residentComputeWaitPending;
    }
    if (m_particleGpuSystemManager) {
        const auto gpuParticles = m_particleGpuSystemManager->TelemetrySnapshot();
        snapshot.gpuParticleSystemCount = gpuParticles.systemCount;
        snapshot.gpuParticleOutputCount = gpuParticles.outputCount;
        snapshot.gpuParticleCapacity = gpuParticles.totalCapacity;
        snapshot.gpuParticleLastScheduledFrame = gpuParticles.lastScheduledFrame;
        snapshot.gpuParticleScheduledSystemCount = gpuParticles.scheduledSystemCount;
        snapshot.gpuParticleSimulatingSystemCount = gpuParticles.simulatingSystemCount;
        snapshot.gpuParticleRenderingSystemCount = gpuParticles.renderingSystemCount;
        snapshot.gpuParticleRequestedSpawnCount = gpuParticles.requestedSpawnCount;
        snapshot.gpuParticleContinuationSystemCount = gpuParticles.continuationSystemCount;
        snapshot.gpuParticleContinuationCapacity = gpuParticles.totalContinuationCapacity;
        snapshot.gpuParticleContinuationProgramGeneration = gpuParticles.maximumContinuationProgramGeneration;
        snapshot.gpuParticleContinuationPrepareRecordCalls = gpuParticles.continuationPrepareRecordCalls;
        snapshot.gpuParticleContinuationClassifyRecordCalls = gpuParticles.continuationClassifyRecordCalls;
        snapshot.gpuParticleContinuationDispatchRecordCalls = gpuParticles.continuationDispatchRecordCalls;
        snapshot.gpuParticleContinuationResetPendingCount = gpuParticles.continuationResetPendingCount;
        snapshot.gpuParticleContactRuntimeSystemCount = gpuParticles.contactRuntimeSystemCount;
        snapshot.gpuParticleContactRecordCapacity = gpuParticles.totalContactRecordCapacity;
        snapshot.gpuParticleContactWorkItemCapacity = gpuParticles.totalContactWorkItemCapacity;
        snapshot.gpuParticleContactResidentBytes = gpuParticles.totalContactResidentBytes;
        snapshot.gpuParticleContactPrepareRecordCalls = gpuParticles.contactPrepareRecordCalls;
        snapshot.gpuParticleContactSolveRecordCalls = gpuParticles.contactSolveRecordCalls;
        snapshot.gpuParticleCollisionSceneRevision = gpuParticles.collisionSceneRevision;
        snapshot.gpuParticleCollisionSceneColliderCount = gpuParticles.collisionSceneColliderCount;
        snapshot.gpuParticleCollisionSceneTopologyRevision = gpuParticles.collisionSceneTopologyRevision;
        snapshot.gpuParticleCollisionSceneMeshVertexCount = gpuParticles.collisionSceneMeshVertexCount;
        snapshot.gpuParticleCollisionSceneMeshIndexCount = gpuParticles.collisionSceneMeshIndexCount;
        snapshot.gpuParticleCollisionSceneMeshBvhNodeCount = gpuParticles.collisionSceneMeshBvhNodeCount;
    }
    snapshot.gameRenderMs = m_lastGameRenderMs;
    snapshot.gameOnlyFrameMs = m_gameOnlyFrameMs;
    snapshot.sceneUpdateMs = m_sceneUpdateMs;
    snapshot.guiBuildMs = m_guiBuildMs;
    snapshot.prepareFrameMs = m_prepareFrameMs;
    if (m_gui) {
        const auto scheduler = m_gui->GetFrameSchedulerSnapshot();
        snapshot.guiFrame = m_gui->GetFrameCounter();
        snapshot.guiFrameRequested = scheduler.requested;
        snapshot.guiFrameIntervalMs = scheduler.intervalMs;
        snapshot.guiFrameUntilDueMs = scheduler.untilDueMs;
        snapshot.guiFrameConsumeCount = scheduler.consumeCount;
        snapshot.guiFrameApprovedCount = scheduler.approvedCount;
        snapshot.guiFrameForcedCount = scheduler.forcedCount;
        snapshot.guiFrameRequestCount = scheduler.requestCount;
        snapshot.guiPanelTimesMs = m_gui->GetLastPanelTimesMs();
        snapshot.guiPanelSubTimesMs = m_gui->GetLastPanelSubTimesMs();
    }
    return snapshot;
}

uint64_t InxRenderer::BeginFramePerformanceWindow(size_t sampleCount)
{
    if (sampleCount == 0 || sampleCount > 65536)
        throw std::invalid_argument("Frame performance sample count must be between 1 and 65536");
    m_framePerformanceHistory.reserve(sampleCount);
    m_framePerformanceHistory.clear();
    m_framePerformanceSampleLimit = sampleCount;
    m_framePerformanceWindowActive = true;
    m_framePerformanceStart = {};
    if (m_frameWorkOwner)
        m_frameWorkOwner->BeginSourceProfile();
    return m_frameCount + 1;
}

void InxRenderer::RecordFramePerformanceSample(const RenderFrameResult &result, FrameClock::time_point drawEnd,
                                               double lateWorkMs, double runtimeContinuationMs)
{
    auto &sample = m_framePerformanceSample;
    sample.frame = m_frameCount;
    sample.opportunity = m_frameWorkOwner->Opportunity();
    sample.startNs =
        std::chrono::duration_cast<std::chrono::nanoseconds>(m_framePerformanceStart.time_since_epoch()).count();
    sample.frameMs = std::chrono::duration<double, std::milli>(drawEnd - m_framePerformanceStart).count();
    sample.hostMs = std::chrono::duration<double, std::milli>(FrameClock::now() - m_framePerformanceStart).count();
    sample.lateWorkMs = lateWorkMs;
    sample.runtimeContinuationMs = runtimeContinuationMs;
    sample.submitted = result.submitted;
    sample.presented = result.presentationAcceptedNs != 0;
    m_framePerformanceStart = {};
    m_framePerformanceHistory.push_back(sample);

    if (m_framePerformanceHistory.size() == m_framePerformanceSampleLimit) {
        m_framePerformanceWindowActive = false;
        if (m_frameWorkOwner)
            m_frameWorkOwner->EndSourceProfile();
    }
}

RendererFramePerformanceSnapshot InxRenderer::GetFramePerformanceWindow() const
{
    RendererFramePerformanceSnapshot snapshot;
    const size_t count = m_framePerformanceHistory.size();
    snapshot.sampleCount = count;
    snapshot.targetSampleCount = m_framePerformanceSampleLimit;
    snapshot.active = m_framePerformanceWindowActive;
    if (m_frameWorkOwner)
        snapshot.workSources = m_frameWorkOwner->GetSourceProfile();
    if (count == 0)
        return snapshot;

    snapshot.firstFrame = m_framePerformanceHistory.front().frame;
    snapshot.lastFrame = m_framePerformanceHistory.back().frame;
    const auto slowest = [&](auto duration) {
        std::vector<RendererFramePerformanceSample> samples((std::min)(count, size_t{16}));
        std::partial_sort_copy(m_framePerformanceHistory.begin(), m_framePerformanceHistory.end(), samples.begin(),
                               samples.end(), [&](const auto &left, const auto &right) {
                                   const auto a = duration(left), b = duration(right);
                                   return a > b || (a == b && left.opportunity < right.opportunity);
                               });
        return samples;
    };
    snapshot.slowestFrames = slowest([](const auto &sample) { return sample.hostMs; });
    snapshot.slowestInputFrames = slowest([](const auto &sample) { return sample.inputMs - sample.inputPhases[7]; });
    for (const auto &sample : m_framePerformanceHistory) {
        snapshot.queuedInputEvents += sample.inputEventCount;
        snapshot.rawMouseMotions += sample.rawMouseMotionCount;
        snapshot.dispatchedMouseMotions += sample.dispatchedMouseMotionCount;
        snapshot.idleFrames += sample.inputIdle;
        snapshot.submittedFrames += sample.submitted;
        snapshot.presentedFrames += sample.presented;
        snapshot.unavailableGpuFrames += sample.gpuSlotUnavailable;
    }

    std::vector<double> scratch;
    scratch.reserve(count);
    const auto metric = [&](auto select) {
        UIPerformanceMetricStats stats;
        stats.sampleCount = count;
        if (count == 0)
            return stats;
        scratch.clear();
        double sum = 0.0;
        double minVal = (std::numeric_limits<double>::max)();
        double maxVal = std::numeric_limits<double>::lowest();
        for (const auto &sample : m_framePerformanceHistory) {
            const double val = select(sample);
            scratch.push_back(val);
            sum += val;
            if (val < minVal)
                minVal = val;
            if (val > maxVal)
                maxVal = val;
        }
        stats.meanMs = sum / static_cast<double>(count);
        stats.maxMs = maxVal;
        if (minVal == maxVal || count == 1) {
            stats.medianMs = minVal;
            stats.p95Ms = minVal;
            stats.p99Ms = minVal;
            return stats;
        }
        const auto selectFraction = [&](double fraction, size_t partitionEnd) {
            const double position = fraction * static_cast<double>(count - 1);
            const size_t lower = static_cast<size_t>(std::floor(position));
            const size_t upper = static_cast<size_t>(std::ceil(position));
            std::nth_element(scratch.begin(), scratch.begin() + static_cast<ptrdiff_t>(upper),
                             scratch.begin() + static_cast<ptrdiff_t>(partitionEnd));
            const double upperVal = scratch[upper];
            if (lower == upper)
                return std::pair<double, size_t>{upperVal, upper};
            const double lowerVal = *std::max_element(scratch.begin(), scratch.begin() + static_cast<ptrdiff_t>(upper));
            return std::pair<double, size_t>{lowerVal + (upperVal - lowerVal) * (position - static_cast<double>(lower)),
                                             upper};
        };
        const auto [p99, end99] = selectFraction(0.99, count);
        const auto [p95, end95] = selectFraction(0.95, end99 + 1);
        const auto [p50, end50] = selectFraction(0.50, end95 + 1);
        (void)end50;
        stats.p99Ms = p99;
        stats.p95Ms = p95;
        stats.medianMs = p50;
        return stats;
    };
    snapshot.frame = metric([](const auto &sample) { return sample.frameMs; });
    snapshot.host = metric([](const auto &sample) { return sample.hostMs; });
    snapshot.lateWork = metric([](const auto &sample) { return sample.lateWorkMs; });
    snapshot.gameOnly = metric([](const auto &sample) { return sample.gameOnlyMs; });
    snapshot.render = metric([](const auto &sample) { return sample.renderMs; });
    snapshot.scene = metric([](const auto &sample) { return sample.sceneMs; });
    snapshot.gui = metric([](const auto &sample) { return sample.guiMs; });
    snapshot.prepare = metric([](const auto &sample) { return sample.prepareMs; });
    snapshot.input = metric([](const auto &sample) { return sample.inputMs; });
    snapshot.callbacks = metric([](const auto &sample) { return sample.callbacksMs; });
    snapshot.preDrawSetup = metric([](const auto &sample) { return sample.preDrawSetupMs; });
    snapshot.viewSchedule = metric([](const auto &sample) { return sample.viewScheduleMs; });
    snapshot.postSubmit = metric([](const auto &sample) { return sample.postSubmitMs; });
    snapshot.postDrawCallback = metric([](const auto &sample) { return sample.postDrawCallbackMs; });
    snapshot.gpuWait = metric([](const auto &sample) { return sample.gpuWaitMs; });
    snapshot.draw = metric([](const auto &sample) { return sample.drawMs; });
    for (size_t index = 0; index < snapshot.inputPhases.size(); ++index)
        snapshot.inputPhases[index] = metric([index](const auto &sample) { return sample.inputPhases[index]; });
    for (size_t index = 0; index < snapshot.drawPhases.size(); ++index)
        snapshot.drawPhases[index] = metric([index](const auto &sample) { return sample.drawPhases[index]; });
    return snapshot;
}

void InxRenderer::RecordUIPerformanceFrame()
{
    if (!m_gui)
        return;

    const size_t slot = m_uiPerformanceWriteIndex;
    // Store a non-zero stamp so default-initialized history slots never look valid.
    const uint64_t frame = m_frameCount + 1;
    m_uiBuildHistory.values[slot] = m_guiBuildMs;
    m_uiBuildHistory.frames[slot] = frame;

    for (const auto &[name, value] : m_gui->GetLastPanelTimesMs()) {
        auto &history = m_uiPanelHistory[name];
        history.values[slot] = value;
        history.frames[slot] = frame;
    }
    for (const auto &[panelName, stages] : m_gui->GetLastPanelSubTimesMs()) {
        auto &panelHistory = m_uiPanelSubHistory[panelName];
        for (const auto &[stageName, value] : stages) {
            auto &history = panelHistory[stageName];
            history.values[slot] = value;
            history.frames[slot] = frame;
        }
    }

    m_uiPerformanceWriteIndex = (slot + 1) % UI_PERFORMANCE_HISTORY_SIZE;
    m_uiPerformanceSampleCount = (std::min)(m_uiPerformanceSampleCount + 1, UI_PERFORMANCE_HISTORY_SIZE);
}

RendererUIPerformanceSnapshot InxRenderer::GetUIPerformanceSnapshot(size_t maxSamples) const
{
    RendererUIPerformanceSnapshot snapshot;
    const size_t count = (std::min)({maxSamples, m_uiPerformanceSampleCount, UI_PERFORMANCE_HISTORY_SIZE});
    if (count == 0)
        return snapshot;

    const size_t firstSlot =
        (m_uiPerformanceWriteIndex + UI_PERFORMANCE_HISTORY_SIZE - count) % UI_PERFORMANCE_HISTORY_SIZE;
    const size_t lastSlot = (m_uiPerformanceWriteIndex + UI_PERFORMANCE_HISTORY_SIZE - 1) % UI_PERFORMANCE_HISTORY_SIZE;
    snapshot.firstFrame = m_uiBuildHistory.frames[firstSlot] - 1;
    snapshot.lastFrame = m_uiBuildHistory.frames[lastSlot] - 1;
    snapshot.sampleCount = count;

    const auto summarize = [&](const UIMetricHistory &history) {
        std::vector<double> values;
        values.reserve(count);
        for (size_t index = 0; index < count; ++index) {
            const size_t slot = (firstSlot + index) % UI_PERFORMANCE_HISTORY_SIZE;
            if (history.frames[slot] == m_uiBuildHistory.frames[slot])
                values.push_back(history.values[slot]);
        }

        UIPerformanceMetricStats stats;
        stats.sampleCount = values.size();
        if (values.empty())
            return stats;
        stats.meanMs = std::accumulate(values.begin(), values.end(), 0.0) / static_cast<double>(values.size());
        std::sort(values.begin(), values.end());
        const size_t medianIndex = (values.size() - 1) / 2;
        stats.medianMs =
            values.size() % 2 == 0 ? (values[medianIndex] + values[medianIndex + 1]) * 0.5 : values[medianIndex];
        const size_t p95Index = static_cast<size_t>(std::ceil(static_cast<double>(values.size()) * 0.95)) - 1;
        stats.p95Ms = values[(std::min)(p95Index, values.size() - 1)];
        const size_t p99Index = static_cast<size_t>(std::ceil(static_cast<double>(values.size()) * 0.99)) - 1;
        stats.p99Ms = values[(std::min)(p99Index, values.size() - 1)];
        stats.maxMs = values.back();
        return stats;
    };

    snapshot.guiBuild = summarize(m_uiBuildHistory);
    for (const auto &[name, history] : m_uiPanelHistory) {
        auto stats = summarize(history);
        if (stats.sampleCount > 0)
            snapshot.panelTimes.emplace(name, stats);
    }
    for (const auto &[panelName, stages] : m_uiPanelSubHistory) {
        auto &outputStages = snapshot.panelSubTimes[panelName];
        for (const auto &[stageName, history] : stages) {
            auto stats = summarize(history);
            if (stats.sampleCount > 0)
                outputStages.emplace(stageName, stats);
        }
        if (outputStages.empty())
            snapshot.panelSubTimes.erase(panelName);
    }
    return snapshot;
}

} // namespace infernux
