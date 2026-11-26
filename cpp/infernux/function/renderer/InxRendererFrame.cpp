#include "InxRenderer.h"
#include "CaptureService.h"
#include "gui/PreviewImage.h"
#include <core/math/DepthConvention.h>
#include <core/types/ShaderBuildStatistics.h>
// Explicit includes for all subsystem types that were forward-declared in
// InxRenderer.h. These are required here so that unique_ptr destructors,
// make_unique calls, and member-function calls all have complete types.
#include "EditorGizmos.h"
#include "EditorTools.h"
#include "GameScreenOutputs.h"
#include "GizmosDrawCallBuffer.h"
#include "InxVkCoreModular.h"
#include "MsaaPolicy.h"
#include "OutlineRenderer.h"
#include "ScenePickingService.h"
#include "SceneRenderGraph.h"
#include "SceneRenderTarget.h"
#include "ScriptableRenderContext.h"
#include "gui/InxGUI.h"
#include "gui/InxGUIContext.h"
#include "gui/InxGUISemantics.h"
#include "gui/InxScreenUIRenderer.h"
#include "gui/UIMaterialTextureResolver.h"
#include "particle/ParticleGpuBounds.h"
#include "particle/ParticleGpuCollisionScene.h"
#include "particle/ParticleGpuCuller.h"
#include "particle/ParticleGpuDrawRegistry.h"
#include "particle/ParticleGpuMigrator.h"
#include "particle/ParticleGpuRibbonTopology.h"
#include "particle/ParticleGpuSorter.h"
#include "particle/ParticleGpuSystemManager.h"
#include "particle/ParticleSceneSources.h"
#include "rhi/RhiComputeBuffer.h"
#include "rhi/RhiComputeHost.h"
#include "rhi/RhiRenderTexture.h"
#include "vk/RenderGraph.h"
#include "vk/RhiVulkanTypes.h"
#include "vk/VkHandle.h"
#include <SDL3/SDL.h>
#include <algorithm>
#include <charconv>
#include <chrono>
#include <cmath>
#include <core/config/EngineConfig.h>
#include <core/config/MathConstants.h>
#include <core/threading/FrameWorkOwner.h>
#include <core/threading/JobSystem.h>
#include <cstdlib>
#include <cstring>
#include <function/resources/AssetDatabase/AssetDatabase.h>
#include <function/resources/AssetRegistry/AssetRegistry.h>
#include <function/resources/InxMaterial/InxMaterial.h>
#include <function/resources/InxMesh/InxMesh.h>
#include <function/scene/Camera.h>
#include <function/scene/Collider.h>
#include <function/scene/GameObject.h>
#include <function/scene/Light.h>
#include <function/scene/LightingData.h>
#include <function/scene/MeshRenderer.h>
#include <function/scene/PrimitiveMeshes.h>
#include <function/scene/Scene.h>
#include <function/scene/SceneManager.h>
#include <function/scene/SceneRenderBridge.h>
#include <function/scene/SkinnedMeshRenderer.h>
#include <function/scene/TransformECSStore.h>
#include <function/scene/physics/PhysicsECSStore.h>
#include <function/scene/physics/PhysicsWorld.h>
#include <glm/gtc/matrix_transform.hpp>
#include <glm/gtc/type_ptr.hpp>
#include <iomanip>
#include <iostream>
#include <limits>
#include <numeric>
#include <platform/filesystem/InxPath.h>
#include <platform/window/InxView.h>
#include <sstream>
#include <stdexcept>
#include <unordered_set>

namespace infernux
{

const RenderViewData *InxRenderer::MainScreenCamera(const RenderWorldFrame &frame)
{
    const RenderViewData *main = nullptr;
    const RenderViewData *first = nullptr;
    for (const auto &view : frame.Views()) {
        if (view.editorView || view.renderToTexture)
            continue;
        if (view.isMainCamera)
            main = &view;
        if (!first && view.pixelWidth && view.pixelHeight)
            first = &view;
    }
    return main ? main : first;
}

RenderFrameResult InxRenderer::DrawFrame(bool pace)
{
    if (m_drawingFrame)
        throw std::logic_error("DrawFrame cannot reenter an active frame");
    const bool samplePerformanceFrame = m_framePerformanceWindowActive;
    auto &performanceSample = m_framePerformanceSample;
    if (samplePerformanceFrame) {
        m_framePerformanceStart = FrameClock::now();
        performanceSample = {};
    }
    struct FrameScope
    {
        bool &active;
        uint64_t &cameraRequestSerial;
        uint64_t viewRequestSerial;
        void CloseCameraRequests()
        {
            cameraRequestSerial = viewRequestSerial + 1;
        }
        ~FrameScope()
        {
            active = false;
            CloseCameraRequests();
        }
    } frameScope{m_drawingFrame, m_cameraRequestSerial, ++m_viewRequestSerial};
    m_drawingFrame = true;
    SceneRenderBridge &bridge = SceneRenderBridge::Instance();
    const auto finishStoppedFrame = [this]() {
        if (m_frameWorkOwner->IsAccepting())
            return false;
        m_gui->CompleteInputFrame();
        SceneManager::Instance().FinishStepPresentation(false);
        return true;
    };
    RetireReplacedViewTargets();
    SyncPrimaryScreenRequest();
    if (m_gameScreenOutputs)
        m_gameScreenOutputs->Poll();
    // Calculate delta time
    auto currentTime = std::chrono::steady_clock::now();
    m_deltaTime = std::chrono::duration<float>(currentTime - m_lastFrameTime).count();
    m_lastFrameTime = currentTime;

    // Deterministic stepping (Infernux::Tick in graphical mode) supplies the
    // exact simulation delta; the wall clock only reset m_lastFrameTime above
    // so a later free-running frame does not observe a stale timestamp.
    const bool explicitDelta = m_nextFrameDeltaTimeOverride >= 0.0f && m_nextFrameDeltaIsExplicit;
    if (m_nextFrameDeltaTimeOverride >= 0.0f) {
        m_deltaTime = m_nextFrameDeltaTimeOverride;
        m_nextFrameDeltaTimeOverride = -1.0f;
        m_nextFrameDeltaIsExplicit = false;
    }
    m_totalTime += m_deltaTime;
    m_smoothDeltaTime += (m_deltaTime - m_smoothDeltaTime) * 0.1f;

    // ========================================================================
    // Frame Profiler - aggregates per-phase timings and reports at a bounded cadence.
    // Controlled by INFERNUX_FRAME_PROFILE in ProfileConfig.h (0 = off, 1 = on).
    // ========================================================================

#if INFERNUX_FRAME_PROFILE
    struct FrameProfiler
    {
        using Clock = std::chrono::high_resolution_clock;
        using TimePoint = Clock::time_point;
        TimePoint stamps[16];
        int idx = 0;
        void stamp()
        {
            if (idx < 16)
                stamps[idx++] = Clock::now();
        }
        float ms(int a, int b) const
        {
            return std::chrono::duration<float, std::milli>(stamps[b] - stamps[a]).count();
        }
    };
    FrameProfiler _fp;
    static int _fpCounter = 0;
    static auto _fpLastReport = std::chrono::steady_clock::now();
    static double _fpAccum[12] = {};
    static double _deltaAccumMs = 0.0;
    static double _srpSceneViewMs = 0;
    static double _srpGameViewMs = 0;
    static std::vector<double> _frameTimeSamples;
    static std::vector<double> _fixedStepFrameSamples;
    static std::vector<double> _renderOnlyFrameSamples;
    static InxRenderer::FrameDetailTiming _detailAccum;
    static SceneManager::FrameProfile _sceneAccum;
    static std::unordered_map<std::string, double> _guiAccum;
    static std::unordered_map<std::string, double> _inspSubAccum;
    static std::unordered_map<std::string, double> _hierSubAccum;
    static std::unordered_map<std::string, double> _projectSubAccum;
    struct FramePacingAccum
    {
        double targetFps = 0.0;
        double elapsedBeforeSleepMs = 0.0;
        double frameBudgetMs = 0.0;
        double requestedSleepMs = 0.0;
        double actualSleepMs = 0.0;
        int sleptFrames = 0;
        int idleFrames = 0;
        int wokeByEventFrames = 0;
        int wokeByInputFrames = 0;
        int wokeByWindowFrames = 0;
        int wokeByOtherFrames = 0;
        int inputFrames = 0;
        int playBypassFrames = 0;
        uint64_t queuedEvents = 0;
        uint64_t mouseMotionEvents = 0;
        uint64_t dispatchedMouseMotions = 0;
        double inputBeginFrameMs = 0.0;
        double inputSdlPollMs = 0.0;
        double inputQueuedDispatchMs = 0.0;
        double inputImGuiDispatchMs = 0.0;
        double inputManagerDispatchMs = 0.0;
        double inputSyntheticDispatchMs = 0.0;
        double inputWindowQueryMs = 0.0;
    };
    static FramePacingAccum _pacingAccum;
    _fp.stamp(); // [0] frame start
#endif

#if INFERNUX_FRAME_PROFILE
    m_frameDetailTiming = {};
#endif

    // NOTE: do NOT reset m_lastGameRenderMs here — Python panels read it
    // during BuildFrame() which runs BEFORE the game camera render pass.
    // The value from the previous frame is the correct one for display.

    // Window events
    const auto inputStart = samplePerformanceFrame ? FrameClock::now() : FrameClock::time_point{};
    m_view->ProcessEvent(pace, samplePerformanceFrame || INFERNUX_FRAME_PROFILE);
    if (samplePerformanceFrame) {
        performanceSample.inputMs = std::chrono::duration<double, std::milli>(FrameClock::now() - inputStart).count();
        const auto &pacing = m_view->GetLastPacingSample();
        performanceSample.inputPhases = {pacing.inputBeginFrameMs,      pacing.inputSdlPollMs,
                                         pacing.inputQueuedDispatchMs,  pacing.inputImGuiDispatchMs,
                                         pacing.inputManagerDispatchMs, pacing.inputSyntheticDispatchMs,
                                         pacing.inputWindowQueryMs,     pacing.actualSleepMs};
        performanceSample.inputEventCount = pacing.queuedEventCount;
        performanceSample.rawMouseMotionCount = pacing.mouseMotionEventCount;
        performanceSample.dispatchedMouseMotionCount = pacing.dispatchedMouseMotionCount;
        performanceSample.inputIdle = pacing.idleMode;
    }
    if (finishStoppedFrame())
        return {};
    // Surface capabilities may leave the extent to the application (Wayland,
    // Retina). Publish the current pixel extent, never the requested initial
    // window size, before surface/swapchain recreation consumes it.
    m_vkCore->SetWindowSize(static_cast<uint32_t>(m_view->m_framebufferWidth),
                            static_cast<uint32_t>(m_view->m_framebufferHeight));
    const uint64_t syntheticSequence = m_view->GetLastProcessedSyntheticInputSequence();
    if (syntheticSequence != 0 && syntheticSequence != m_lastSemanticSyntheticInputSequence) {
        m_lastSemanticSyntheticInputSequence = syntheticSequence;
        // Synthetic SDL events are consumed before the GUI build below.
        // They must also wake the scheduler explicitly: semantic capture can
        // remain enabled across frames, so treating the capture request itself
        // as a level-triggered force would allow the scheduler's force edge to
        // be consumed only once. A new input sequence is the authoritative
        // wake boundary for both editor and Player GUI input.
        if (m_gui)
            m_gui->RequestSyntheticInputFrame();
        // Player mode has no semantic editor snapshot, but still needs the
        // same GUI wake/consumption boundary for its Python UI callbacks.
        if (!m_guiPlayerMode)
            InxGUISemantics::RequestSnapshot(syntheticSequence);
    } else if (m_view->NeedsImmediateGuiRefresh()) {
        // Continuous semantic capture can hold the force level high. Wake each
        // physical input batch before the next input frame clears its edges.
        m_gui->RequestFrame();
    }
#if INFERNUX_FRAME_PROFILE
    _fp.stamp(); // [1] after input/event processing
    _deltaAccumMs += static_cast<double>(m_deltaTime) * 1000.0;
    if (m_view) {
        const auto &pacing = m_view->GetLastPacingSample();
        _pacingAccum.targetFps += pacing.targetFps;
        _pacingAccum.elapsedBeforeSleepMs += pacing.elapsedBeforeSleepMs;
        _pacingAccum.frameBudgetMs += pacing.frameBudgetMs;
        _pacingAccum.requestedSleepMs += pacing.requestedSleepMs;
        _pacingAccum.actualSleepMs += pacing.actualSleepMs;
        _pacingAccum.sleptFrames += pacing.slept ? 1 : 0;
        _pacingAccum.idleFrames += pacing.idleMode ? 1 : 0;
        _pacingAccum.wokeByEventFrames += pacing.wokeByEvent ? 1 : 0;
        _pacingAccum.wokeByInputFrames += pacing.wokeByInputEvent ? 1 : 0;
        _pacingAccum.wokeByWindowFrames += pacing.wokeByWindowEvent ? 1 : 0;
        _pacingAccum.wokeByOtherFrames += pacing.wokeByOtherEvent ? 1 : 0;
        _pacingAccum.inputFrames += pacing.hadInputEvent ? 1 : 0;
        _pacingAccum.playBypassFrames += pacing.playModeBypass ? 1 : 0;
        _pacingAccum.queuedEvents += pacing.queuedEventCount;
        _pacingAccum.mouseMotionEvents += pacing.mouseMotionEventCount;
        _pacingAccum.dispatchedMouseMotions += pacing.dispatchedMouseMotionCount;
        _pacingAccum.inputBeginFrameMs += pacing.inputBeginFrameMs;
        _pacingAccum.inputSdlPollMs += pacing.inputSdlPollMs;
        _pacingAccum.inputQueuedDispatchMs += pacing.inputQueuedDispatchMs;
        _pacingAccum.inputImGuiDispatchMs += pacing.inputImGuiDispatchMs;
        _pacingAccum.inputManagerDispatchMs += pacing.inputManagerDispatchMs;
        _pacingAccum.inputSyntheticDispatchMs += pacing.inputSyntheticDispatchMs;
        _pacingAccum.inputWindowQueryMs += pacing.inputWindowQueryMs;
    }
#endif

    // Run the pre-GUI callback after input processing, even while the window
    // is minimized. Authoring/reload runs before UI work and before the native
    // scene frame, independently of whether a swapchain can present.
    // Actual ImGui/Vulkan work remains below the minimized early return.
    const auto callbacksStart =
        samplePerformanceFrame ? std::chrono::steady_clock::now() : std::chrono::steady_clock::time_point{};
    if (auto callback = m_frameBeginCallback)
        callback(m_deltaTime);
    if (finishStoppedFrame())
        return {};
    if (auto callback = m_preGuiCallback)
        callback();
    if (finishStoppedFrame())
        return {};
    if (samplePerformanceFrame)
        performanceSample.callbacksMs =
            std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - callbacksStart).count();

    // Deferred owner work must also advance when no image can be presented.
    // Call only outside SceneManager's active frame: either before Update,
    // or after EndFrame on the draw/submission paths below.
    const auto runDeferredTasks = [this]() {
        if (auto callback = m_postDrawCallback)
            callback();
    };

    if (!pace)
        m_vkCore->WaitForPresentation();
    const auto acknowledgeDesktopPresentation = [this](const auto &receipt) {
        if (receipt.acceptedNs && m_pendingDesktopPresentationRevision)
            m_gui->AcknowledgePresentation(m_pendingDesktopPresentationRevision);
        if (!m_vkCore->HasQueuedPresentation())
            m_pendingDesktopPresentationRevision = 0;
    };
    auto presentation = m_vkCore->PollQueuedPresentation();
    acknowledgeDesktopPresentation(presentation);
    if (m_vkCore->ConsumeFirstVisiblePresentation())
        m_view->RevealAfterFirstPresentation();
    if (m_vkCore->ConsumePresentationSurfaceLost())
        m_view->RequestSurfaceRecreation();

    if (m_view->NeedsSurfaceRecreation() && !m_view->IsApplicationInBackground() &&
        !m_vkCore->HasQueuedPresentation()) {
        const bool recreated =
            m_vkCore && m_vkCore->RecreatePresentationSurface([this](VkInstance instance, VkSurfaceKHR *surface) {
                return m_view->TryCreateSurface(instance, surface);
            });
        if (recreated)
            m_view->AcknowledgeSurfaceRecreation();
    }

    auto &sceneManager = SceneManager::Instance();
    const bool windowSuspended = m_view->IsMinimized();
    const bool presentationPending = m_vkCore->HasQueuedPresentation();
    const bool displayAvailable = !windowSuspended && !presentationPending;
    // A semantic capture or synthetic input can need a GUI build even while
    // the window has no output. Simulation and camera rendering follow their
    // normal paths below.
    const bool forceGuiBuild = m_view->NeedsImmediateGuiRefresh() ||
                               ((!m_guiPlayerMode || windowSuspended) && InxGUISemantics::HasPendingCaptureRequest());
    const bool guiScheduled = (!windowSuspended || forceGuiBuild) && m_gui->ScheduleFrameBuild(forceGuiBuild);
#if INFERNUX_FRAME_PROFILE
    double gpuPrepareMs = 0.0;
#endif
    const auto prepareGpuFrame = [&](bool collectRetired, uint64_t timeoutNanoseconds = 0) {
        const auto waitStart =
            samplePerformanceFrame ? std::chrono::steady_clock::now() : std::chrono::steady_clock::time_point{};
#if INFERNUX_FRAME_PROFILE
        const auto start = std::chrono::high_resolution_clock::now();
#endif
        const bool ready = m_vkCore->TryPrepareCurrentFrame(timeoutNanoseconds);
        if (ready && collectRetired)
            m_vkCore->CollectRetiredGpuResources();
        if (samplePerformanceFrame)
            performanceSample.gpuWaitMs +=
                std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - waitStart).count();
#if INFERNUX_FRAME_PROFILE
        gpuPrepareMs =
            std::chrono::duration<double, std::milli>(std::chrono::high_resolution_clock::now() - start).count();
#endif
        return ready;
    };

    // Input capture belongs to the host frame. Its draw data can be rebuilt
    // even while the GPU still owns the presentation slot.
    m_guiBuildMs = 0.0;
    bool slotReady = guiScheduled && prepareGpuFrame(true);
    if (guiScheduled) {
        const auto start = std::chrono::high_resolution_clock::now();
        const auto updateViewedWorld = [this, &bridge](bool prepare) {
            const uint64_t previous = bridge.GetEditorViewedWorldId();
            const WorldExecutionScope previousView(bridge.GetEditorViewedWorld());
            const uint64_t next = m_editorViewWorldProvider(prepare);
            if (next != previous) {
                m_sceneRenderedWorldId = 0;
                if (m_scenePickingService)
                    m_scenePickingService->CancelPending("The viewed World changed");
                if (m_sceneRenderGraph)
                    m_sceneRenderGraph->ClearCachedViewSubmission();
            }
            bridge.SetEditorViewedWorld(next);
        };
        if (!m_guiPlayerMode && m_editorViewWorldProvider) {
            updateViewedWorld(true);
        }
        {
            const auto *viewedWorld = bridge.GetEditorViewedWorld();
            const WorldQueryScope worldQueries(m_guiPlayerMode || viewedWorld != nullptr);
            const WorldExecutionScope editorView(m_guiPlayerMode ? nullptr : bridge.GetEditorViewedWorld());
            // Editor panels query the viewed World but consume live Host input.
            const InputReadScope hostInput({}, 0);
            m_gui->BuildScheduledFrame(slotReady && displayAvailable);
        }
        // Combo/tile selection is made during this GUI build. Its next render
        // service must consume that view, without changing the primary World.
        if (!m_guiPlayerMode && m_editorViewWorldProvider) {
            updateViewedWorld(false);
        }
        m_view->NotifyGuiFrameBuilt();
        m_guiBuildMs =
            std::chrono::duration<double, std::milli>(std::chrono::high_resolution_clock::now() - start).count();
        RecordUIPerformanceFrame();
    }
    if (finishStoppedFrame())
        return {};
    // Update scene system
    auto _sceneUpdateStart = std::chrono::high_resolution_clock::now();
    auto _scenePhaseT0 = std::chrono::high_resolution_clock::now();
    const auto gamePacing = pace && !explicitDelta ? GetGameFramePacing() : GameFramePacing{};
    const float gameFrameRate = gamePacing.framesPerSecond;
    const std::function<bool(const RuntimeWorld &)> acceptsNextGameFrame =
        gameFrameRate > 0 && !windowSuspended
            ? std::function<bool(const RuntimeWorld &)>([this](const RuntimeWorld &world) {
                  return HasAcceptedGameFrame(world);
              })
            : nullptr;
    struct RuntimeRenderOpportunity
    {
        SceneManager &scenes;
        const std::function<bool(const RuntimeWorld &)> &acceptsNextFrame;
        ~RuntimeRenderOpportunity()
        {
            // Let visible paced Game outputs accept the current publication
            // before admitting another. Scene drawing and Present are independent.
            scenes.FinishRuntimeRenderOpportunity(acceptsNextFrame);
        }
    } renderOpportunity{sceneManager, acceptsNextGameFrame};
    sceneManager.ServiceRuntimeFrames(*m_frameWorkOwner, m_deltaTime, explicitDelta, gamePacing, true);
    if (finishStoppedFrame())
        return {};
    m_gui->CompleteInputFrame();
    ConsumeSceneTemporalDiscontinuity();
#if INFERNUX_FRAME_PROFILE
    m_frameDetailTiming.sceneUpdateCallMs =
        std::chrono::duration<double, std::milli>(std::chrono::high_resolution_clock::now() - _scenePhaseT0).count();
    m_frameDetailTiming.frameCacheBeginMs = 0.0;
    m_frameDetailTiming.lateUpdateCallMs = 0.0;
    m_frameDetailTiming.frameCacheEndMs = 0.0;
#endif
    auto _sceneUpdateEnd = std::chrono::high_resolution_clock::now();
    m_sceneUpdateMs = std::chrono::duration<double, std::milli>(_sceneUpdateEnd - _sceneUpdateStart).count();
    // Logic and input have had their turn. If the next graphics slot is still
    // occupied, wait briefly for a reusable graphics slot instead of spinning
    // the Host or waiting on a physics submission. Explicit Tick only polls.
    constexpr uint64_t graphicsSlotWaitNs = 500'000;
    if (!slotReady)
        slotReady = prepareGpuFrame(!guiScheduled, pace && !windowSuspended ? graphicsSlotWaitNs : 0);
    // Calls after view selection belong to the next opportunity. A skipped
    // opportunity leaves the camera's resident texture available as-is.
    frameScope.CloseCameraRequests();
    if (!slotReady) {
        if (samplePerformanceFrame) {
            performanceSample.gpuSlotUnavailable = true;
            performanceSample.sceneMs = m_sceneUpdateMs;
            performanceSample.guiMs = m_guiBuildMs;
        }
        sceneManager.FinishStepPresentation(false);
        runDeferredTasks();
        RequestFullSpeedFrame();
        // A queued present already owns the display on its independent queue.
        // The late scheduler can use the work queues while this image waits.
        return {presentationPending, false, presentation.acceptedNs};
    }
#if INFERNUX_FRAME_PROFILE
    _fp.stamp(); // [2] after scene update and GPU frame preparation
#endif

    // A presentation started in the previous opportunity may have settled
    // while this opportunity serviced input, Fixed and Update.
    if (presentationPending) {
        const auto ready = m_vkCore->PollQueuedPresentation();
        acknowledgeDesktopPresentation(ready);
        if (ready.acceptedNs)
            presentation = ready;
    }
    const int presentMode = m_vkCore->GetPresentMode();
    const bool pacePlayer = m_guiPlayerMode && pace && !explicitDelta;
    const bool syncedPlayer = pacePlayer && (presentMode == 2 || presentMode == 3);
    const int syncInterval = GetDisplaySyncInterval();
    FrameClock::duration screenPeriod{};
    // FIFO feedback covers ordinary refresh pacing. Use a screen deadline
    // for longer intervals, or for the software cap with VSync disabled.
    if (syncedPlayer && (syncInterval > 1 || !m_vkCore->HasDisplayCompletionFeedback()))
        screenPeriod = m_view->GetDisplayRefreshPeriod() * (std::max)(1, syncInterval);
    if (pacePlayer && gameFrameRate > 0 && (!syncedPlayer || syncInterval == 0)) {
        const auto capPeriod = std::chrono::duration_cast<FrameClock::duration>(
            std::chrono::duration<double>(1.0 / gameFrameRate));
        screenPeriod = (std::max)(screenPeriod, capPeriod);
    }
    const auto screenTime = screenPeriod != FrameClock::duration{} ? FrameClock::now() : FrameClock::time_point{};
    if (screenPeriod == FrameClock::duration{})
        m_nextPlayerScreenFrame = {};
    const bool needsWindowCapture = HasPendingCapture(CaptureSource::Editor);
    const bool stepping = sceneManager.HasPendingRuntimeSteps();
    const bool screenDue = screenTime >= m_nextPlayerScreenFrame || stepping || needsWindowCapture;
    const bool allowPresentation = !windowSuspended && screenDue && !m_vkCore->HasQueuedPresentation() &&
                                   m_vkCore->RefreshPresentationSize();
    const auto surfaceRevision = m_vkCore->GetPresentationViewContext().revision;
    if (surfaceRevision != m_desktopSurfaceRevision) {
        m_desktopSurfaceRevision = surfaceRevision;
        m_gui->InvalidatePresentation();
    }
    // Explicit screen consumers and off-screen cameras are still selected by
    // ShouldRenderGameCamera while the standalone window waits for the display.
    const bool gatePlayerScreen = syncedPlayer || screenPeriod != FrameClock::duration{};
    const bool allowViewportViews = (gatePlayerScreen ? allowPresentation : !windowSuspended) || stepping;
    const bool allowGameViews = allowViewportViews ||
                                (gatePlayerScreen && gameFrameRate > 0 && !windowSuspended &&
                                 sceneManager.IsPlaying() && !sceneManager.IsPaused());
    const bool sceneViewActive =
        (((allowViewportViews && m_sceneViewVisible) || HasPendingCapture(CaptureSource::Scene) ||
          (m_scenePickingService && m_scenePickingService->HasPendingRecord())) &&
         m_sceneRenderTarget && m_sceneRenderTarget->IsReady() && m_sceneRenderTarget->GetWidth() > 1 &&
         m_sceneRenderTarget->GetHeight() > 1);

    // Pick up poses that have already completed during GUI work. Views use the
    // last published World if the next GPU step still owns its output.
    if (sceneManager.HasPendingRuntimeContinuation())
        sceneManager.ContinueRuntimeFrames(*m_frameWorkOwner, {}, false);
    auto _prepareStart = std::chrono::high_resolution_clock::now();
    // This is the actual Host extraction boundary for editor views and
    // previews. Logical World completion has its own publication callback.
    sceneManager.EmitRuntimeFrameBarrier(SceneManager::RuntimeFrameBarrier::RenderExtraction);
    if (finishStoppedFrame())
        return {};
    if (!sceneManager.IsRuntimeWorldManagementActive())
        PrepareWorldRenderInputs();
    if (m_runtimeViewPlansDirty)
        RefreshRuntimeViewPlans();
    // Geometry or renderer dependencies can take several Host opportunities
    // to prepare. Keep their exact World source until this view consumes it.
    const auto *editorWorld = bridge.GetEditorViewedWorld();
    const auto previousEditorFrame = bridge.AcquirePreparedEditorFrame();
    const bool reuseEditorPublication =
        sceneViewActive && editorWorld && sceneManager.IsRuntimeWorldManagementActive() && previousEditorFrame &&
        previousEditorFrame->WorldId() == editorWorld->id &&
        previousEditorFrame->SimulationEpoch() == editorWorld->simulation.simulationEpoch &&
        !m_consumedSceneFrame.Matches(previousEditorFrame->WorldId(), previousEditorFrame->SimulationEpoch(),
                                     previousEditorFrame->CompletedWorldFrame());
    bridge.PrepareFrame(sceneViewActive, reuseEditorPublication);
    SyncPrimaryScreenRequest();
    const bool gameViewActive = HasActiveGameViews(allowGameViews);
    auto _prepareEnd = std::chrono::high_resolution_clock::now();
    m_prepareFrameMs = std::chrono::duration<double, std::milli>(_prepareEnd - _prepareStart).count();
#if INFERNUX_FRAME_PROFILE
    _fp.stamp(); // [3] after PrepareFrame (CollectRenderables)
#endif

    // Begin a new mesh preparation and retention cycle for these views.
    if (m_vkCore) {
        m_vkCore->AdvanceEnsureFrame();
    }

    std::vector<uint64_t> skippedAuthorGameCameras;
    // A compiled view is reusable, but each draw must request it again.
    if (m_renderPipeline) {
        EditorGizmosContext gizmoCtx;
        if (m_editorGizmos) {
            gizmoCtx.gizmos = m_editorGizmos.get();
            gizmoCtx.editorTools = m_editorTools.get();
            gizmoCtx.componentGizmos = m_componentGizmos.get();
            auto &registry = AssetRegistry::Instance();
            gizmoCtx.gizmoMaterial = registry.GetBuiltinMaterial("GizmoMaterial");
            gizmoCtx.gridMaterial = registry.GetBuiltinMaterial("GridMaterial");
            gizmoCtx.editorToolsMaterial = registry.GetBuiltinMaterial("EditorToolsMaterial");
            gizmoCtx.componentGizmosMaterial = registry.GetBuiltinMaterial("ComponentGizmosMaterial");
            gizmoCtx.componentGizmoIconMaterial = registry.GetBuiltinMaterial("ComponentGizmoIconMaterial");
            gizmoCtx.cameraGizmoIconMaterial = registry.GetBuiltinMaterial("ComponentGizmoCameraIconMaterial");
            gizmoCtx.lightGizmoIconMaterial = registry.GetBuiltinMaterial("ComponentGizmoLightIconMaterial");
            gizmoCtx.particleGizmoIconMaterial = registry.GetBuiltinMaterial("ComponentGizmoParticleIconMaterial");
            gizmoCtx.selectedObjectId = m_selectedObjectId;
            const auto *viewed = bridge.GetEditorViewedWorld();
            gizmoCtx.activeScene = viewed ? viewed->scenes.active : nullptr;
            gizmoCtx.iconDpiScale = m_gui ? m_gui->GetDisplayScale() : 1.0f;
        }

        // ---- Scene View: always use editor camera ----
        if (sceneViewActive) {
            auto *viewedWorld = bridge.GetEditorViewedWorld();
            const WorldExecutionScope editorView(viewedWorld);
            Camera *editorCam = SceneManager::Instance().GetEditorCameraController().GetCamera();

            // World-space Billboard UI is gameplay-facing UI.  The Scene view
            // still renders meshes and receives editor rays through editorCam,
            // while billboard expansion explicitly follows the active Game
            // Camera used by scripts and the Game panel.
            if (m_sceneRenderGraph) {
                auto source = bridge.AcquirePreparedEditorFrame();
                if (sceneManager.IsRuntimeWorldManagementActive()) {
                    const auto &publication = bridge.AcquirePreparedEditorPublication();
                    source = publication ? publication->world : nullptr;
                }
                const auto *gameBillboardCam = source ? MainScreenCamera(*source) : nullptr;
                m_sceneRenderGraph->SetBillboardViewMatrix(
                    gameBillboardCam ? gameBillboardCam->view
                                     : (editorCam ? editorCam->GetViewMatrix() : glm::mat4(1.0f)));
            }

#if INFERNUX_FRAME_PROFILE
            auto _srpT0 = std::chrono::high_resolution_clock::now();
#endif
            const auto frame = editorCam ? bridge.AcquirePreparedFrameForCamera(editorCam->GetComponentID()) : nullptr;
            const auto *view = frame ? frame->FindView(editorCam->GetComponentID()) : nullptr;
            const bool alreadyDrawn =
                view && viewedWorld && viewedWorld->simulation.isPlaying && !viewedWorld->simulation.isPaused &&
                m_consumedSceneFrame.submitted &&
                m_consumedSceneFrame.Matches(view->worldId, view->simulationEpoch, view->completedWorldFrame) &&
                m_consumedSceneFrame.viewProjection == view->viewProjection &&
                m_sceneRenderedTargetGeneration == m_sceneRenderTargetGeneration;
            if (view && (!alreadyDrawn || HasPendingCapture(CaptureSource::Scene) ||
                         (m_scenePickingService && m_scenePickingService->HasPendingRecord()))) {
                ScriptableRenderContext capture(m_vkCore.get(), m_sceneRenderGraph.get(), m_viewRequestSerial, gizmoCtx,
                                                frame, *view);
                if (frame->IsSharedSceneView()) {
                    const auto &publication = bridge.AcquirePreparedEditorPublication();
                    if (publication && publication->worldUI)
                        capture.SetWorldUISnapshot(publication->worldUI);
                }
                m_renderPipeline->RenderSelectedView(capture, capture.GetView());
                const auto plan = capture.CapturePlan();
                if (plan->state == RenderViewPlanState::Skipped)
                    m_consumedSceneFrame = {view->worldId, view->simulationEpoch, view->completedWorldFrame};
                ScriptableRenderContext context(m_vkCore.get(), m_sceneRenderGraph.get(), m_viewRequestSerial, gizmoCtx,
                                                *plan);
                context.ExecutePlan(plan);
            }
#if INFERNUX_FRAME_PROFILE
            auto _srpT1 = std::chrono::high_resolution_clock::now();
            _srpSceneViewMs += std::chrono::duration<double, std::milli>(_srpT1 - _srpT0).count();
#endif
        }

        // ---- Game View: one context and one RenderView per active camera ----
        if (gameViewActive) {
            const auto _srpT2 = std::chrono::high_resolution_clock::now();
            uint32_t authorScreenSelections = 0, authorSkippedScreenSelections = 0;
            for (const auto *view : FindGameCamerasCached()) {
                if (!ShouldRenderGameCamera(view, allowGameViews))
                    continue;
                if (sceneManager.IsRuntimeWorldManagementActive()) {
                    const auto &publication = m_gamePublications.at(view->worldId);
                    if (publication->renderPolicyRevision != m_renderPolicyRevision ||
                        (!view->renderToTexture && publication->screenConfig->samples != GameScreens().Samples())) {
                        GameScreens().WaitForPublication(
                            view->worldId,
                            "Waiting for this World's render plan to match the current pipeline and sample count");
                        continue;
                    }
                }
                const auto frame = m_gameSources.at(view->worldId);
                if (!frame)
                    throw std::logic_error("Published Game view has no matching World/camera source: " +
                                           std::to_string(view->worldId) + "/" + std::to_string(view->cameraId));
                EditorGizmosContext content;
                if (!sceneManager.IsRuntimeWorldManagementActive())
                    content.activeScene = sceneManager.GetActiveScene();
                std::shared_ptr<const RenderViewPlan> plan;
                if (sceneManager.IsRuntimeWorldManagementActive()) {
                    const auto completed = m_gamePublications.at(view->worldId);
                    if (!completed || completed->world != frame)
                        throw std::logic_error("Game work plan does not belong to its admitted source");
                    plan = completed->plans.at(view->cameraId);
                } else {
                    const auto existing = m_gameRenderGraphs.find(view->cameraId);
                    auto *previousGraph = existing == m_gameRenderGraphs.end() ? nullptr : existing->second.get();
                    ScriptableRenderContext capture(m_vkCore.get(), previousGraph, m_viewRequestSerial, content, frame,
                                                    *view);
                    m_renderPipeline->RenderSelectedView(capture, capture.GetView());
                    plan = capture.CapturePlan();
                    if (!view->renderToTexture) {
                        ++authorScreenSelections;
                        if (plan->state == RenderViewPlanState::Skipped) {
                            ++authorSkippedScreenSelections;
                            skippedAuthorGameCameras.push_back(view->cameraId);
                        }
                    }
                }
                // Selection is CPU work and precedes writable GPU admission.
                // A legal omission owns no slot and is distinct from pending.
                if (plan->state != RenderViewPlanState::Submitted)
                    continue;
                if (!view->renderToTexture) {
                    const auto publication = m_gamePublications.find(view->worldId);
                    if (!GameScreens().Prepare(view->worldId, frame,
                                               publication == m_gamePublications.end() ? nullptr : publication->second))
                        continue;
                }
                auto *graph = EnsureGameRenderGraph(view);
                if (!graph)
                    continue;
                graph->SetBillboardViewMatrix(view->view);
                ScriptableRenderContext context(m_vkCore.get(), graph, m_viewRequestSerial, content, *plan);
                context.ExecutePlan(plan);
            }
            if (authorScreenSelections && authorScreenSelections == authorSkippedScreenSelections)
                (void)GameScreens().ValidateColorContract(sceneManager.AuthoringWorld().id, {}, false);
            const auto _srpT3 = std::chrono::high_resolution_clock::now();
            m_lastGameRenderMs = std::chrono::duration<double, std::milli>(_srpT3 - _srpT2).count();
#if INFERNUX_FRAME_PROFILE
            _srpGameViewMs += m_lastGameRenderMs;
#endif
        }
    } else {
        INXLOG_ERROR("No render pipeline set — scene will not be rendered. "
                     "Call engine.set_render_pipeline(DefaultRenderPipelineAsset()) to activate rendering.");
    }

    if (sceneViewActive && m_sceneViewVisible && !windowSuspended && m_sceneCameraPreviewId)
        PrepareSceneCameraPreview();

    // All runtime UI packets now exist. Their dynamic font images must be
    // resident before Scene/Game command recording, including the first draw.
    if (m_gui)
        m_gui->PrepareRuntimeFontTextures();

    // The current pipeline submissions decide the shared screen attachments.
    const auto retainedScreenViews = CollectRequestedViews(sceneViewActive, gameViewActive, skippedAuthorGameCameras);
    if (CheckAndApplyMsaaRequest()) {
        sceneManager.FinishStepPresentation(false);
        runDeferredTasks();
        return {false, false, presentation.acceptedNs};
    }
#if INFERNUX_FRAME_PROFILE
    _fp.stamp(); // [4] after RenderPipeline::Render (Python SRP)
#endif

#if INFERNUX_FRAME_PROFILE
    _fp.stamp(); // [5] before lighting and view preparation
#endif

    UpdateSceneLighting();
#if INFERNUX_FRAME_PROFILE
    _fp.stamp(); // [6] after UpdateSceneLighting
#endif

    // Lazy-init and update outline renderer
    if (sceneViewActive && m_outlineRenderer && m_sceneRenderTarget && m_vkCore) {
        m_outlineRenderer->Initialize(m_vkCore.get(), m_sceneRenderTarget.get());
        if (ShouldDrawSelectionOutline())
            m_outlineRenderer->SetOutlineObjectIds(m_selectedOutlineObjectIds);
        else
            m_outlineRenderer->SetOutlineObjectIds({});
    } else if (m_outlineRenderer) {
        m_outlineRenderer->SetOutlineObjectIds({});
    }

    if (m_sceneRenderGraph)
        m_sceneRenderGraph->SetOutlineRenderer(sceneViewActive ? m_outlineRenderer.get() : nullptr);

    UpdateViewSchedule();
    // EnsureGraphBuilt prepares the current shadow-caster demand as well as
    // visible geometry. Sweep only after that demand has marked its inputs;
    // otherwise moving a camera retires meshes its new shadow views still use.
    if (sceneViewActive || gameViewActive)
        CleanupDrawCallBuffers(retainedScreenViews);
    const bool pendingStepView = sceneManager.HasPendingRuntimeSteps() &&
                                 std::any_of(m_scheduledViews.begin(), m_scheduledViews.end(), [](const auto &view) {
                                     return view.waitingForResult && view.graph->HasPendingBufferInputs(true);
                                 });
    StageEngineGlobalsUBO();

    // Stage view-local constants and grow shared instance streams before
    // recording so later passes cannot rewrite already-bound descriptors.
    size_t requiredInstances = 0;
    for (const auto index : m_viewSchedule.order) {
        auto *graph = m_scheduledViews[index].graph;
        if (graph->HasCachedCameraVP()) {
            const glm::mat4 previous = graph->GetPreviousViewProj();
            (void)graph->StageCameraMatrices(graph->GetCachedView(), graph->GetCachedProj(), &previous);
        }
        if (graph->HasCachedDrawCalls())
            requiredInstances += graph->GetCachedDrawCalls().size();
        if (graph->HasCachedShadowDrawCalls())
            requiredInstances += graph->GetCachedShadowDrawCalls().size() * graph->GetCameraShadowViewCount();
    }
#if INFERNUX_FRAME_PROFILE
    _fp.stamp(); // [7] after Outline+GraphBuild+UBO staging
#endif
    m_vkCore->PreallocateInstances(requiredInstances);

    // Render frame with scene camera
    sceneManager.EmitRuntimeFrameBarrier(SceneManager::RuntimeFrameBarrier::RenderGraph);
    // Publish physical scene data once, before either GPU recording path.
    // This also retires history on frames with no particle compute work.
    UpdateParticleCollisionScene();
    // Shared Scene/Preview targets and authored RenderTextures can change
    // beneath cached ImGui commands. Game screens instead expose completed
    // sample revisions; submitting their next work image is not new desktop
    // content until that sample is ready.
    for (const auto index : m_viewSchedule.order) {
        const auto *graph = m_scheduledViews[index].graph;
        const auto &camera = graph->GetCachedCameraView();
        if (graph->GetRenderViewContext().kind == rhi::RenderViewKind::Game && !camera.renderToTexture)
            continue;
        const auto *target = graph->GetOutputTarget();
        if ((target && m_gui->IsTextureReferencedByCurrentDrawData(target->GetImGuiTextureId())) ||
            m_gui->IsRenderTextureReferencedByCurrentDrawData(camera.outputTexture))
            m_gui->InvalidatePresentation();
    }
    const auto desktopRevision = m_gui->RefreshPresentationRevision();
    const bool presentDesktop = allowPresentation && (needsWindowCapture || m_gui->NeedsPresentation());
    using WindowOutput = InxVkCoreModular::WindowOutput;
    const auto windowOutput = !presentDesktop     ? WindowOutput::Disabled
                              : needsWindowCapture ? WindowOutput::DisplayAndCapture
                                                   : WindowOutput::Display;
    const auto drawStart =
        samplePerformanceFrame ? std::chrono::steady_clock::now() : std::chrono::steady_clock::time_point{};
    const auto previousCompletionEpoch = m_vkCore->GetLastSubmittedCompletionEpoch();
    const auto submittedPresentation =
        m_vkCore->DrawFrame(windowOutput, samplePerformanceFrame ? &performanceSample.drawPhases : nullptr,
                            pace && !explicitDelta);
    if (submittedPresentation.acceptedNs)
        presentation = submittedPresentation;
    const bool desktopSubmitted =
        presentDesktop && (submittedPresentation.acceptedNs || m_vkCore->HasQueuedPresentation());
    if (desktopSubmitted) {
        if (submittedPresentation.acceptedNs)
            m_gui->AcknowledgePresentation(desktopRevision);
        else
            m_pendingDesktopPresentationRevision = desktopRevision;
    }
    if (samplePerformanceFrame)
        performanceSample.drawMs =
            std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - drawStart).count();
    const bool renderSubmitted = m_vkCore->GetLastSubmittedCompletionEpoch() != previousCompletionEpoch;
    if (renderSubmitted) {
        if (desktopSubmitted && screenPeriod != FrameClock::duration{} && screenTime >= m_nextPlayerScreenFrame) {
            const auto next = m_nextPlayerScreenFrame + screenPeriod;
            m_nextPlayerScreenFrame = next > screenTime ? next : screenTime + screenPeriod;
        }
        ++m_frameCount;
        sceneManager.CommitSkinPoseHistories();
    }
    if (m_vkCore->ConsumeFirstVisiblePresentation())
        m_view->RevealAfterFirstPresentation();
    if (m_vkCore->ConsumePresentationSurfaceLost()) {
        // VK_ERROR_SURFACE_LOST_KHR cannot be repaired by recreating a
        // swapchain against the old VkSurfaceKHR. Route it through the same
        // platform-surface rebind used by Android lifecycle transitions.
        m_view->RequestSurfaceRecreation();
    }
    SubmitPendingCaptureReadbacks(renderSubmitted);
#if INFERNUX_FRAME_PROFILE
    _fp.stamp(); // [8] after VkCore::DrawFrame (GPU submit + present)
#endif

    sceneManager.FinishStepPresentation((renderSubmitted || !presentDesktop) && !pendingStepView);

    // Budget accounting is diagnostic work, not a per-second render task. At
    // uncapped frame rates a 60-frame cadence runs every ~86 ms and the VMA
    // statistics query dominates the 99th percentile. Five seconds still
    // bounds residency well before a scene can exhaust the device budget.
    m_gpuResidencyCheckAccumulatorMs += static_cast<double>(m_deltaTime) * 1000.0;
    if (m_gpuResidencyCheckAccumulatorMs >= 5000.0) {
        m_gpuResidencyCheckAccumulatorMs = 0.0;
        (void)TrimGpuResidencyBudget();
    }

    // Compute game-only frame cost: sum of game phases, excluding editor UI.
    m_gameOnlyFrameMs = m_sceneUpdateMs + m_prepareFrameMs + m_lastGameRenderMs;

    // ========================================================================
    // Post-draw callback: scene loading / deferred tasks that must run
    // AFTER GPU submission.  The Python callback pumps OS events itself
    // (via engine.pump_events()) when performing heavy scene loads, so
    // we no longer sandwich every frame with SDL_PumpEvents here.
    // ========================================================================
    runDeferredTasks();

    if (samplePerformanceFrame) {
        performanceSample.gameOnlyMs = m_gameOnlyFrameMs;
        performanceSample.renderMs = m_lastGameRenderMs;
        performanceSample.sceneMs = m_sceneUpdateMs;
        performanceSample.guiMs = m_guiBuildMs;
        performanceSample.prepareMs = m_prepareFrameMs;
    }

    // ========================================================================
    // Unified Frame Profiler output. Require enough samples, then throttle by
    // wall time so an uncapped Debug Player cannot flood the engine log.
    // ========================================================================
#if INFERNUX_FRAME_PROFILE
    {
        _fp.stamp();                    // [9] end of frame
        _fpAccum[0] += _fp.ms(0, 9);    // total frame
        _fpAccum[1] += _fp.ms(0, 1);    // Input
        _fpAccum[2] += m_sceneUpdateMs; // Scene+Late
        _fpAccum[3] += gpuPrepareMs;    // GPUFence
        _fpAccum[4] += m_guiBuildMs;    // UI
        _fpAccum[5] += _fp.ms(2, 3);    // Prepare
        _fpAccum[6] += _fp.ms(3, 4);    // Render (Python SRP)
        _fpAccum[7] += _fp.ms(4, 5);    // CleanupBuffers
        _fpAccum[8] += _fp.ms(5, 6);    // Lighting
        _fpAccum[9] += _fp.ms(6, 7);    // Outline+Graph+UBO
        _fpAccum[10] += _fp.ms(7, 8);   // DrawFrame (submit+present)
        _fpAccum[11] += _fp.ms(8, 9);   // End

        _detailAccum.frameCacheBeginMs += m_frameDetailTiming.frameCacheBeginMs;
        _detailAccum.sceneUpdateCallMs += m_frameDetailTiming.sceneUpdateCallMs;
        _detailAccum.lateUpdateCallMs += m_frameDetailTiming.lateUpdateCallMs;
        _detailAccum.frameCacheEndMs += m_frameDetailTiming.frameCacheEndMs;
        _detailAccum.cleanupCollectIdsMs += m_frameDetailTiming.cleanupCollectIdsMs;
        _detailAccum.cleanupReleaseMs += m_frameDetailTiming.cleanupReleaseMs;
        _detailAccum.cleanupActiveIds += m_frameDetailTiming.cleanupActiveIds;
        _detailAccum.lightingCollectMs += m_frameDetailTiming.lightingCollectMs;
        _detailAccum.lightingShadowEditorMs += m_frameDetailTiming.lightingShadowEditorMs;
        _detailAccum.lightingShadowGameMs += m_frameDetailTiming.lightingShadowGameMs;
        _detailAccum.lightingUploadMs += m_frameDetailTiming.lightingUploadMs;

        const auto &sceneProfile = SceneManager::Instance().GetLastFrameProfile();
        const double totalFrameMs = _fp.ms(0, 9);
        _frameTimeSamples.push_back(totalFrameMs);
        if (sceneProfile.fixedSteps > 0.0)
            _fixedStepFrameSamples.push_back(totalFrameMs);
        else
            _renderOnlyFrameSamples.push_back(totalFrameMs);
        _sceneAccum.editorCameraMs += sceneProfile.editorCameraMs;
        _sceneAccum.editorUpdateMs += sceneProfile.editorUpdateMs;
        _sceneAccum.pendingStartsMs += sceneProfile.pendingStartsMs;
        _sceneAccum.syncExternalMovesMs += sceneProfile.syncExternalMovesMs;
        _sceneAccum.syncCollidersMs += sceneProfile.syncCollidersMs;
        _sceneAccum.fixedUpdateMs += sceneProfile.fixedUpdateMs;
        _sceneAccum.physicsStepMs += sceneProfile.physicsStepMs;
        _sceneAccum.physicsEventsMs += sceneProfile.physicsEventsMs;
        _sceneAccum.syncRigidbodiesMs += sceneProfile.syncRigidbodiesMs;
        _sceneAccum.interpolationMs += sceneProfile.interpolationMs;
        _sceneAccum.gameplayUpdateMs += sceneProfile.gameplayUpdateMs;
        _sceneAccum.lateUpdateMs += sceneProfile.lateUpdateMs;
        _sceneAccum.audioMs += sceneProfile.audioMs;
        _sceneAccum.endFrameMs += sceneProfile.endFrameMs;
        _sceneAccum.fixedSteps += sceneProfile.fixedSteps;

        const auto &panelTimes = m_gui->GetLastPanelTimesMs();
        for (const auto &name : m_gui->GetRenderableOrder()) {
            auto it = panelTimes.find(name);
            if (it != panelTimes.end()) {
                _guiAccum[name] += it->second;
            }
        }

        const auto &panelSubTimes = m_gui->GetLastPanelSubTimesMs();
        const auto accumulatePanelSubTimes = [&panelSubTimes](const char *panelName, auto &destination) {
            const auto panel = panelSubTimes.find(panelName);
            if (panel == panelSubTimes.end())
                return;
            for (const auto &kv : panel->second)
                destination[kv.first] += kv.second;
        };
        accumulatePanelSubTimes("inspector", _inspSubAccum);
        accumulatePanelSubTimes("hierarchy", _hierSubAccum);
        accumulatePanelSubTimes("project", _projectSubAccum);

        ++_fpCounter;
        const auto _fpReportNow = std::chrono::steady_clock::now();
        if (_fpCounter >= INFERNUX_FRAME_PROFILE_WINDOW &&
            _fpReportNow - _fpLastReport >= std::chrono::seconds(INFERNUX_FRAME_PROFILE_REPORT_INTERVAL_SECONDS)) {
            const double kWindow = static_cast<double>(_fpCounter);
            const auto percentile = [](const std::vector<double> &samples, double fraction) {
                if (samples.empty())
                    return 0.0;
                std::vector<double> sorted = samples;
                std::sort(sorted.begin(), sorted.end());
                const size_t index = static_cast<size_t>(std::round(fraction * static_cast<double>(sorted.size() - 1)));
                return sorted[index];
            };
            const auto sampleMean = [](const std::vector<double> &samples) {
                return samples.empty()
                           ? 0.0
                           : std::accumulate(samples.begin(), samples.end(), 0.0) / static_cast<double>(samples.size());
            };
            std::ostringstream oss;
            oss << std::fixed << std::setprecision(2);
            oss << "[Profile] avg" << _fpCounter << " frame=" << (_fpAccum[0] / kWindow) << "ms"
                << " p50=" << percentile(_frameTimeSamples, 0.50) << "ms"
                << " p95=" << percentile(_frameTimeSamples, 0.95) << "ms"
                << " p99=" << percentile(_frameTimeSamples, 0.99) << "ms"
                << " min=" << percentile(_frameTimeSamples, 0.00) << "ms"
                << " max=" << percentile(_frameTimeSamples, 1.00) << "ms"
                << " | Delta=" << (_deltaAccumMs / kWindow) << "ms" << " | Input=" << (_fpAccum[1] / kWindow) << "ms"
                << " | Scene+Late=" << (_fpAccum[2] / kWindow) << "ms" << " | GPUFence=" << (_fpAccum[3] / kWindow)
                << "ms" << " | UI=" << (_fpAccum[4] / kWindow) << "ms" << " | Prepare=" << (_fpAccum[5] / kWindow)
                << "ms" << " | Render=" << (_fpAccum[6] / kWindow) << "ms" << "(SV=" << (_srpSceneViewMs / kWindow)
                << "ms GV=" << (_srpGameViewMs / kWindow) << "ms)" << " | Cleanup=" << (_fpAccum[7] / kWindow) << "ms"
                << " | Lighting=" << (_fpAccum[8] / kWindow) << "ms" << " | Graph+UBO=" << (_fpAccum[9] / kWindow)
                << "ms" << " | DrawFrame=" << (_fpAccum[10] / kWindow) << "ms" << " | End=" << (_fpAccum[11] / kWindow)
                << "ms";

            {
                const auto bridgeProfile = SceneRenderBridge::Instance().GetProfileSnapshot();
                const auto srcProfile = ScriptableRenderContext::GetProfileSnapshot();
                const auto deletionStats =
                    m_vkCore ? m_vkCore->GetRetirementQueue().GetStats() : GpuRetirementQueue::Stats{};

                oss << "\n  FrameCache: begin=" << (_detailAccum.frameCacheBeginMs / kWindow)
                    << "ms updateCall=" << (_detailAccum.sceneUpdateCallMs / kWindow)
                    << "ms lateCall=" << (_detailAccum.lateUpdateCallMs / kWindow)
                    << "ms end=" << (_detailAccum.frameCacheEndMs / kWindow) << "ms" << "\n  PrepareDetail: total="
                    << (bridgeProfile.prepareCalls ? bridgeProfile.prepareMs / bridgeProfile.prepareCalls : 0.0)
                    << "ms collect="
                    << (bridgeProfile.prepareCalls ? bridgeProfile.collectMs / bridgeProfile.prepareCalls : 0.0)
                    << "ms update="
                    << (bridgeProfile.prepareCalls ? bridgeProfile.updateMs / bridgeProfile.prepareCalls : 0.0)
                    << "ms cull="
                    << (bridgeProfile.prepareCalls ? bridgeProfile.cullMs / bridgeProfile.prepareCalls : 0.0)
                    << "ms sort="
                    << (bridgeProfile.prepareCalls ? bridgeProfile.sortMs / bridgeProfile.prepareCalls : 0.0)
                    << "ms fastCalls=" << bridgeProfile.prepareFastCalls
                    << " slowCalls=" << bridgeProfile.prepareSlowCalls << " renderables/frame="
                    << (bridgeProfile.prepareCalls ? bridgeProfile.renderables / bridgeProfile.prepareCalls : 0.0)
                    << " visible/frame="
                    << (bridgeProfile.prepareCalls ? bridgeProfile.visible / bridgeProfile.prepareCalls : 0.0)
                    << " cameraCache=" << bridgeProfile.cameraCacheHits << "/" << bridgeProfile.cameraCacheMisses
                    << " miss(world/structure/transform/mask/frustum/vp)=" << bridgeProfile.cameraMissWorld << "/"
                    << bridgeProfile.cameraMissStructural << "/" << bridgeProfile.cameraMissTransform << "/"
                    << bridgeProfile.cameraMissMask << "/" << bridgeProfile.cameraMissFrustum << "/"
                    << bridgeProfile.cameraMissViewProjection
                    << " conservative=" << bridgeProfile.conservativeFullListUses
                    << "\n  SRC: cull=" << (srcProfile.cullCalls ? srcProfile.cullMs / srcProfile.cullCalls : 0.0)
                    << "ms editorCull="
                    << (srcProfile.cullEditorCalls ? srcProfile.cullEditorMs / srcProfile.cullEditorCalls : 0.0)
                    << "ms gameCull="
                    << (srcProfile.cullGameCalls ? srcProfile.cullGameMs / srcProfile.cullGameCalls : 0.0)
                    << "ms applyGraph="
                    << (srcProfile.submitCalls ? srcProfile.applyGraphMs / srcProfile.submitCalls : 0.0)
                    << "ms submit=" << (srcProfile.submitCalls ? srcProfile.submitMs / srcProfile.submitCalls : 0.0)
                    << "ms base=" << (srcProfile.submitCalls ? srcProfile.submitBaseMs / srcProfile.submitCalls : 0.0)
                    << "ms editorAppend="
                    << (srcProfile.submitCalls ? srcProfile.submitEditorAppendMs / srcProfile.submitCalls : 0.0)
                    << "ms ensure="
                    << (srcProfile.submitCalls ? srcProfile.ensureBuffersMs / srcProfile.submitCalls : 0.0)
                    << "ms cache=" << (srcProfile.submitCalls ? srcProfile.cacheGraphMs / srcProfile.submitCalls : 0.0)
                    << "ms finalDraws/submit="
                    << (srcProfile.submitCalls ? srcProfile.finalDrawCalls / srcProfile.submitCalls : 0.0)
                    << " listBorrowed=" << srcProfile.borrowedRendererListSubmits
                    << " listOwned=" << srcProfile.ownedRendererListSubmits << " materialized/frame="
                    << (srcProfile.submitCalls ? srcProfile.materializedDrawCalls / srcProfile.submitCalls : 0.0)
                    << " reuse=" << srcProfile.cachedSubmissionReuses
                    << " reject(editor/visible/shadow/graph/signature)=" << srcProfile.submissionRejectEditorAppenders
                    << "/" << srcProfile.submissionRejectOwnedVisibleList << "/"
                    << srcProfile.submissionRejectOwnedShadowList << "/" << srcProfile.submissionRejectMissingGraph
                    << "/" << srcProfile.submissionRejectSignature
                    << "\n  CleanupDetail: collectIds=" << (_detailAccum.cleanupCollectIdsMs / kWindow)
                    << "ms release=" << (_detailAccum.cleanupReleaseMs / kWindow)
                    << "ms activeIds/frame=" << (_detailAccum.cleanupActiveIds / kWindow)
                    << " retirePending=" << deletionStats.pending << " retireHighWater=" << deletionStats.highWatermark
                    << " retired=" << deletionStats.retired << " retirePushed=" << deletionStats.pushed
                    << "\n  LightingDetail: collect=" << (_detailAccum.lightingCollectMs / kWindow)
                    << "ms shadowEditor=" << (_detailAccum.lightingShadowEditorMs / kWindow)
                    << "ms shadowGame=" << (_detailAccum.lightingShadowGameMs / kWindow)
                    << "ms upload=" << (_detailAccum.lightingUploadMs / kWindow) << "ms";
            }

            // DrawFrame sub-timing breakdown
            if (m_vkCore) {
                double drawSub[infernux::InxVkCoreModular::kDrawSubSlots];
                int drawN = m_vkCore->GetDrawSubTimings(drawSub);
                if (drawN > 0) {
                    double n = static_cast<double>(drawN);
                    const auto rgProfile = infernux::vk::RenderGraph::GetExecuteProfileSnapshot();
                    const auto topPassProfiles = infernux::vk::RenderGraph::GetTopCallbackProfiles(6);
                    const auto &gpuTimestamps = m_vkCore->GetLatestGpuTimestampFrame();
                    uint64_t filteredCalls = 0, filteredEligible = 0, filteredIssued = 0, filteredActualDraws = 0;
                    uint64_t shadowCalls = 0, shadowEligible = 0, shadowIssued = 0, shadowActualDraws = 0;
                    m_vkCore->GetDrawSubCounters(filteredCalls, filteredEligible, filteredIssued, filteredActualDraws,
                                                 shadowCalls, shadowEligible, shadowIssued, shadowActualDraws);
                    oss << "\n  DrawFrame: Acquire=" << (drawSub[0] / n) << "ms RecordAndSubmit=" << (drawSub[1] / n)
                        << "ms Publish=" << (drawSub[2] / n) << "ms Present=" << (drawSub[3] / n) << "ms"
                        << " GPUFrameWait=" << (drawSub[4] / n) << "ms"
                        << "\n    Filtered: total=" << (drawSub[5] / n) << "ms" << " filter=" << (drawSub[6] / n)
                        << "ms" << " sort=" << (drawSub[7] / n) << "ms" << " draw=" << (drawSub[8] / n) << "ms"
                        << " calls/frame=" << (static_cast<double>(filteredCalls) / n) << " eligible/call="
                        << (filteredCalls ? static_cast<double>(filteredEligible) / static_cast<double>(filteredCalls)
                                          : 0.0)
                        << " issued/call="
                        << (filteredCalls ? static_cast<double>(filteredIssued) / static_cast<double>(filteredCalls)
                                          : 0.0)
                        << " vkDraws/frame=" << (static_cast<double>(filteredActualDraws) / n)
                        << "\n    Shadow: total=" << (drawSub[9] / n) << "ms" << " filter=" << (drawSub[10] / n) << "ms"
                        << " sort=" << (drawSub[12] / n) << "ms" << " cull=" << (drawSub[13] / n) << "ms"
                        << " upload=" << (drawSub[14] / n) << "ms" << " batch=" << (drawSub[15] / n) << "ms"
                        << " calls/frame=" << (static_cast<double>(shadowCalls) / n) << " eligible/call="
                        << (shadowCalls ? static_cast<double>(shadowEligible) / static_cast<double>(shadowCalls) : 0.0)
                        << " issued/call="
                        << (shadowCalls ? static_cast<double>(shadowIssued) / static_cast<double>(shadowCalls) : 0.0)
                        << " vkDraws/frame=" << (static_cast<double>(shadowActualDraws) / n)
                        << "\n    RenderGraph: barrier="
                        << (rgProfile.executeCalls ? rgProfile.barrierMs / static_cast<double>(rgProfile.executeCalls)
                                                   : 0.0)
                        << "ms begin="
                        << (rgProfile.executeCalls ? rgProfile.beginPassMs / static_cast<double>(rgProfile.executeCalls)
                                                   : 0.0)
                        << "ms callback="
                        << (rgProfile.executeCalls ? rgProfile.callbackMs / static_cast<double>(rgProfile.executeCalls)
                                                   : 0.0)
                        << "ms end="
                        << (rgProfile.executeCalls ? rgProfile.endPassMs / static_cast<double>(rgProfile.executeCalls)
                                                   : 0.0)
                        << "ms passes/exec="
                        << (rgProfile.executeCalls
                                ? static_cast<double>(rgProfile.passCount) / static_cast<double>(rgProfile.executeCalls)
                                : 0.0)
                        << " gfx/exec="
                        << (rgProfile.executeCalls ? static_cast<double>(rgProfile.graphicsPassCount) /
                                                         static_cast<double>(rgProfile.executeCalls)
                                                   : 0.0)
                        << " barrierCalls/exec="
                        << (rgProfile.executeCalls ? static_cast<double>(rgProfile.barrierCallCount) /
                                                         static_cast<double>(rgProfile.executeCalls)
                                                   : 0.0)
                        << " rhiPipeline/exec="
                        << (rgProfile.executeCalls ? static_cast<double>(rgProfile.rhiPipelineBinds) /
                                                         static_cast<double>(rgProfile.executeCalls)
                                                   : 0.0)
                        << " skipped="
                        << (rgProfile.executeCalls ? static_cast<double>(rgProfile.rhiPipelineBindSkips) /
                                                         static_cast<double>(rgProfile.executeCalls)
                                                   : 0.0)
                        << " rhiGroups/exec="
                        << (rgProfile.executeCalls ? static_cast<double>(rgProfile.rhiGroupBinds) /
                                                         static_cast<double>(rgProfile.executeCalls)
                                                   : 0.0)
                        << " skipped="
                        << (rgProfile.executeCalls ? static_cast<double>(rgProfile.rhiGroupBindSkips) /
                                                         static_cast<double>(rgProfile.executeCalls)
                                                   : 0.0);

                    if (gpuTimestamps.available) {
                        oss << "\n    GPU#" << gpuTimestamps.serial << ':';
                        for (uint32_t i = 0; i < gpuTimestamps.sampleCount; ++i) {
                            const auto &sample = gpuTimestamps.samples[i];
                            oss << ' ' << sample.Name() << '=' << sample.milliseconds << "ms";
                        }
                    }

                    const auto gizmoPass = infernux::vk::RenderGraph::GetCallbackProfile("_ComponentGizmos");
                    if (gizmoPass.calls != 0) {
                        oss << "\n    ComponentGizmos: callback=" << (gizmoPass.totalMs / gizmoPass.calls)
                            << "ms/call calls=" << gizmoPass.calls;
                        double gpuGizmoMs = 0.0;
                        uint32_t gpuGizmoRegions = 0;
                        for (uint32_t i = 0; i < gpuTimestamps.sampleCount; ++i) {
                            if (gpuTimestamps.samples[i].Name() == "_ComponentGizmos") {
                                gpuGizmoMs += gpuTimestamps.samples[i].milliseconds;
                                ++gpuGizmoRegions;
                            }
                        }
                        if (gpuGizmoRegions != 0)
                            oss << " gpu#" << gpuTimestamps.serial << '=' << gpuGizmoMs
                                << "ms regions=" << gpuGizmoRegions;
                    }

                    if (!topPassProfiles.empty()) {
                        oss << "\n    CallbackTop:";
                        for (const auto &entry : topPassProfiles) {
                            oss << ' ' << entry.name << '=' << (drawN ? entry.totalMs / n : 0.0) << "ms" << '('
                                << entry.calls << ')';
                        }
                    }

                    for (const auto &entry : infernux::vk::RenderGraph::GetViewPassProfiles()) {
                        oss << "\n    ViewPass V" << entry.view << "/P" << entry.pass << ' ' << entry.name
                            << ": record=" << entry.recordMs / n << "ms barrier=" << entry.barrierMs / n
                            << "ms callback=" << entry.callbackMs / n << "ms calls=" << entry.calls
                            << " gpuRegions=" << entry.gpuRegions << " gpuNotSampled=" << entry.gpuNotSampled;
                        if (entry.gpuSamples)
                            oss << " gpu=" << entry.gpuMs / static_cast<double>(entry.gpuSamples)
                                << "ms/sample gpuSamples=" << entry.gpuSamples;
                    }

                    const auto particlePassProfiles = infernux::vk::RenderGraph::GetParticlePassProfiles(32);
                    if (!particlePassProfiles.empty()) {
                        oss << "\n    ParticleGPU:";
                        for (const auto &entry : particlePassProfiles) {
                            oss << ' ' << entry.name << "{passes=" << entry.passCalls
                                << ",dispatch=" << entry.dispatchCalls << ",direct=" << entry.directDispatchCalls
                                << ",indirect=" << entry.indirectDispatchCalls << ",workgroups=" << entry.workgroups
                                << ",inputs=" << entry.inputCount << ",barrierPhases=" << entry.barrierPhases
                                << ",draws=" << entry.drawCalls << ",indirectDraws=" << entry.indirectDrawCalls << '}';
                        }
                    }
                }
            }

            oss << "\n  Pacing: target=" << (_pacingAccum.targetFps / kWindow)
                << "fps budget=" << (_pacingAccum.frameBudgetMs / kWindow)
                << "ms elapsed=" << (_pacingAccum.elapsedBeforeSleepMs / kWindow)
                << "ms reqSleep=" << (_pacingAccum.requestedSleepMs / kWindow)
                << "ms actualSleep=" << (_pacingAccum.actualSleepMs / kWindow)
                << "ms slept=" << _pacingAccum.sleptFrames << '/' << static_cast<int>(kWindow)
                << " idle=" << _pacingAccum.idleFrames << '/' << static_cast<int>(kWindow)
                << " wakeByEvent=" << _pacingAccum.wokeByEventFrames << " wakeInput=" << _pacingAccum.wokeByInputFrames
                << " wakeWindow=" << _pacingAccum.wokeByWindowFrames << " wakeOther=" << _pacingAccum.wokeByOtherFrames
                << " input=" << _pacingAccum.inputFrames << " playBypass=" << _pacingAccum.playBypassFrames
                << " events/frame=" << (static_cast<double>(_pacingAccum.queuedEvents) / kWindow)
                << " motion/frame=" << (static_cast<double>(_pacingAccum.mouseMotionEvents) / kWindow)
                << " motionDispatch/frame=" << (static_cast<double>(_pacingAccum.dispatchedMouseMotions) / kWindow);
            oss << "\n    InputDetail: begin=" << (_pacingAccum.inputBeginFrameMs / kWindow)
                << "ms sdlPoll=" << (_pacingAccum.inputSdlPollMs / kWindow)
                << "ms queuedDispatch=" << (_pacingAccum.inputQueuedDispatchMs / kWindow)
                << "ms imgui=" << (_pacingAccum.inputImGuiDispatchMs / kWindow)
                << "ms manager=" << (_pacingAccum.inputManagerDispatchMs / kWindow)
                << "ms synthetic=" << (_pacingAccum.inputSyntheticDispatchMs / kWindow)
                << "ms windowQuery=" << (_pacingAccum.inputWindowQueryMs / kWindow) << "ms";

            oss << "\n  Scene: editorCam=" << (_sceneAccum.editorCameraMs / kWindow)
                << "ms editor=" << (_sceneAccum.editorUpdateMs / kWindow)
                << "ms pending=" << (_sceneAccum.pendingStartsMs / kWindow)
                << "ms syncExt=" << (_sceneAccum.syncExternalMovesMs / kWindow)
                << "ms syncCol=" << (_sceneAccum.syncCollidersMs / kWindow)
                << "ms fixed=" << (_sceneAccum.fixedUpdateMs / kWindow)
                << "ms physics=" << (_sceneAccum.physicsStepMs / kWindow)
                << "ms events=" << (_sceneAccum.physicsEventsMs / kWindow)
                << "ms syncRb=" << (_sceneAccum.syncRigidbodiesMs / kWindow)
                << "ms interp=" << (_sceneAccum.interpolationMs / kWindow)
                << "ms gameplay=" << (_sceneAccum.gameplayUpdateMs / kWindow)
                << "ms late=" << (_sceneAccum.lateUpdateMs / kWindow) << "ms audio=" << (_sceneAccum.audioMs / kWindow)
                << "ms end=" << (_sceneAccum.endFrameMs / kWindow)
                << "ms fixedSteps=" << (_sceneAccum.fixedSteps / kWindow)
                << " fixedFrame=" << sampleMean(_fixedStepFrameSamples) << "ms(" << _fixedStepFrameSamples.size()
                << ") renderFrame=" << sampleMean(_renderOnlyFrameSamples) << "ms(" << _renderOnlyFrameSamples.size()
                << ')';

            double guiTotal = 0.0;
            oss << "\n  UI:";
            for (const auto &name : m_gui->GetRenderableOrder()) {
                auto it = _guiAccum.find(name);
                if (it == _guiAccum.end()) {
                    continue;
                }
                const double avgMs = it->second / kWindow;
                guiTotal += avgMs;
                oss << ' ' << name << '=' << avgMs << "ms";
            }
            oss << " total=" << guiTotal << "ms";

            // Inspector sub-timing breakdown
            if (!_inspSubAccum.empty()) {
                std::vector<std::pair<std::string, double>> inspItems(_inspSubAccum.begin(), _inspSubAccum.end());
                std::sort(inspItems.begin(), inspItems.end(),
                          [](const auto &lhs, const auto &rhs) { return lhs.first < rhs.first; });
                auto isCountMetric = [](const std::string &key) {
                    constexpr char kSuffix[] = "_count";
                    return key.size() >= (sizeof(kSuffix) - 1) &&
                           key.compare(key.size() - (sizeof(kSuffix) - 1), sizeof(kSuffix) - 1, kSuffix) == 0;
                };
                oss << "\n    Inspector:";
                for (const auto &kv : inspItems) {
                    oss << ' ' << kv.first << '=' << (kv.second / kWindow);
                    if (!isCountMetric(kv.first))
                        oss << "ms";
                }
            }
            if (!_hierSubAccum.empty()) {
                std::vector<std::pair<std::string, double>> hierItems(_hierSubAccum.begin(), _hierSubAccum.end());
                std::sort(hierItems.begin(), hierItems.end(),
                          [](const auto &lhs, const auto &rhs) { return lhs.first < rhs.first; });
                oss << "\n    Hierarchy:";
                for (const auto &kv : hierItems)
                    oss << ' ' << kv.first << '=' << (kv.second / kWindow) << "ms";
            }
            if (!_projectSubAccum.empty()) {
                std::vector<std::pair<std::string, double>> projectItems(_projectSubAccum.begin(),
                                                                         _projectSubAccum.end());
                std::sort(projectItems.begin(), projectItems.end(),
                          [](const auto &lhs, const auto &rhs) { return lhs.first < rhs.first; });
                oss << "\n    Project:";
                for (const auto &kv : projectItems)
                    oss << ' ' << kv.first << '=' << (kv.second / kWindow) << "ms";
            }
            // Periodic profiling is diagnostic telemetry, not an engine fault.
            // Keep it visible without poisoning Console warning/error gates.
            INXLOG_INFO(oss.str());
#if INFERNUX_FRAME_PROFILE_TERMINAL
            std::cerr << oss.str() << std::endl;
#endif

            for (double &value : _fpAccum) {
                value = 0.0;
            }
            _deltaAccumMs = 0.0;
            _srpSceneViewMs = 0;
            _srpGameViewMs = 0;
            _frameTimeSamples.clear();
            _fixedStepFrameSamples.clear();
            _renderOnlyFrameSamples.clear();
            _sceneAccum = {};
            _guiAccum.clear();
            _inspSubAccum.clear();
            _hierSubAccum.clear();
            _projectSubAccum.clear();
            _pacingAccum = {};
            _detailAccum = {};
            if (m_vkCore) {
                m_vkCore->ResetDrawSubTimings();
            }
            infernux::vk::RenderGraph::ResetExecuteProfileSnapshot();
            SceneRenderBridge::Instance().ResetProfileSnapshot();
            ScriptableRenderContext::ResetProfileSnapshot();
            _fpCounter = 0;
            _fpLastReport = _fpReportNow;
        }
    }
#endif
    if (pace && windowSuspended)
        SDL_Delay(16);
    return {true, renderSubmitted, presentation.acceptedNs, pendingStepView};
}

// ============================================================================
// DrawFrame sub-methods
// ============================================================================

} // namespace infernux
