// Jolt types hidden behind opaque headers — no Jolt include needed
#include "Collider.h"
#include "GameObject.h"
#include "Light.h"
#include "MeshCollider.h"
#include "MeshRenderer.h"
#include "Rigidbody.h"
#include "SceneManager.h"
#include "SceneManagerInternal.h"
#include "SkeletonInstance.h"
#include "SkinnedMeshRenderer.h"
#include "Transform.h"
#include "TransformECSStore.h"
#include "WorldSnapshot.h"
#include "physics/PhysicsDomain.h"
#include "physics/PhysicsECSStore.h"
#include "physics/PhysicsParticipant.h"
#include "physics/PhysicsWorld.h"
#include <algorithm>
#include <core/log/InxLog.h>
#include <core/threading/FrameWorkOwner.h>
#include <core/threading/JobSystem.h>
#if !defined(INFERNUX_RUNTIME_MINIMAL_HOST)
#include <function/audio/AudioEngine.h>
#endif
#include <function/resources/AssetDependencyGraph.h>
#include <limits>
#include <optional>
#include <platform/input/InputManager.h>

namespace infernux
{

void SceneManager::PublishPhysicsTransformsToRenderer() noexcept
{
    PhysicsECSStore::Instance().NotifyCollisionSceneChanged();
    auto &world = CurrentWorld();
    world.transformPublicationPending = true;
    ++world.render.renderTransformRevision;
    if (world.render.renderTransformRevision == 0)
        world.render.renderTransformRevision = 1;
}

void SceneManager::PublishPhysicsStateToRenderer()
{
    const auto publication = PhysicsWorld::Instance().PublishRenderPoses();
    if (IsOwnerThreadOrUnset()) {
        m_lastFrameProfile.rigidbodySyncCandidates += static_cast<double>(publication.syncedBodies);
        m_lastFrameProfile.interpolationCandidates += static_cast<double>(publication.interpolatedBodies);
    }
}

void SceneManager::NotifyPhysicsPresentation(bool invalidateCpuTransforms)
{
    InvalidatePhysicsSkeletonPoses();
    if (invalidateCpuTransforms) {
        PublishPhysicsTransformsToRenderer();
    } else {
        PhysicsECSStore::Instance().NotifyCollisionSceneChanged();
        CurrentWorld().transformPublicationPending = true;
    }
}

float SceneManager::ConsumeFrameDeltaTime(RuntimeWorld &world, float deltaTime) const noexcept
{
    if (!world.simulation.resetDeltaTimeOnNextFrame)
        return deltaTime;
    // A transition inside this Host may spend time loading after the Host's
    // delta was sampled. Discard that interval only for the affected World.
    if (m_runtimeFrameWork && m_runtimeFrameWork->IsActive() &&
        world.simulation.deltaResetHostOpportunity == m_runtimeFrameWork->Opportunity())
        return 0.0f;
    world.simulation.resetDeltaTimeOnNextFrame = false;
    world.simulation.deltaResetHostOpportunity = 0;
    return 0.0f;
}

void SceneManager::StartRuntimeClock()
{
    auto &world = CurrentWorld();
    m_startupTime = std::chrono::steady_clock::now();
    world.simulation.timeScale = 1.0f;
    ResetFrameTime();
}

void SceneManager::ResetFrameTime()
{
    auto &world = CurrentWorld();
    world.ClearPendingFrames();
    CloseRuntimeFrame(false);
    world.frame.stepInput.reset();
    world.frame.stepLogicalFrameTarget = 0;
    world.simulation.frameTime = {};
    world.simulation.frameTimeSmoother.Reset();
}

void SceneManager::ResetFrameDelta()
{
    auto &world = CurrentWorld();
    world.simulation.resetDeltaTimeOnNextFrame = true;
    world.simulation.deltaResetHostOpportunity =
        m_runtimeFrameWork && m_runtimeFrameWork->IsActive() ? m_runtimeFrameWork->Opportunity() : 0;
    if (world.frame.phase == RuntimeWorld::FramePhase::Idle) {
        world.simulation.frameTime.deltaTime = 0.0f;
        world.simulation.frameTime.unscaledDeltaTime = 0.0f;
        world.simulation.frameTime.smoothDeltaTime = 0.0f;
    }
    world.simulation.frameTimeSmoother.Reset();
}

void SceneManager::AdvanceFrameTime(float unscaledDeltaTime, float scaledDeltaTime)
{
    auto &world = CurrentWorld();
    world.simulation.frameTime.deltaTime = scaledDeltaTime;
    world.simulation.frameTime.unscaledDeltaTime = unscaledDeltaTime;
    world.simulation.frameTime.smoothDeltaTime = world.simulation.frameTimeSmoother.Advance(scaledDeltaTime);
    world.simulation.frameTime.time += static_cast<double>(scaledDeltaTime);
    world.simulation.frameTime.unscaledTime += static_cast<double>(unscaledDeltaTime);
    ++world.simulation.frameTime.frameCount;
}

static bool WaitingForFrameDeadline(const RuntimeWorld &world, double period, double now) noexcept
{
    return period > 0 && !world.simulation.isPaused && !world.frame.pending.empty() &&
           world.frame.pending.front().automaticHost && now < world.frame.nextAutomaticStart;
}

FrameWorkFacts SceneManager::DescribeRuntimeFrames()
{
    const bool early = !m_runtimeFrameWork->IsLate();
    const bool serviceWorlds = !early || m_runtimeFrameWork->IsRequiredService();
    auto &physics = PhysicsWorld::Instance();
    FrameWorkFacts facts;
    if (physics.HasReadyInxPhyGpuBatch()) {
        facts.pending = true;
        facts.host = {0, 0, true, early};
        return facts;
    }
    const auto eligible = [&](const auto &world) {
        if (world->handle->state == "failed" || world->physics->retainingSceneTopology)
            return false;
        const bool failed = world->simulation.fixedPhase == RuntimeWorld::FixedPhase::Failed;
        const bool step = world->simulation.isPaused && world->simulation.pausedStepPending;
        const bool frame = !world->simulation.isPaused &&
                           (world->frame.phase != RuntimeWorld::FramePhase::Idle || !world->frame.pending.empty());
        if (!world->simulation.isPlaying || (!failed && !step && !frame && !world->pausedAuthor.Pending()))
            return false;
        // A coalesced input sample for the next display interval is not
        // unfinished Fixed work. No continuation can advance its Host clock.
        if (!failed && world->frame.phase == RuntimeWorld::FramePhase::Idle && !world->pausedAuthor.Pending() &&
            WaitingForFrameDeadline(*world, m_runtimeFramePeriod, m_runtimeFrameNow) &&
            !world->physics->HasUnsealedGpuWork())
            return false;
        facts.pending = true;
        if (failed)
            return true;
        if (!serviceWorlds)
            return false;
        if (world->frame.phase == RuntimeWorld::FramePhase::Idle && !world->pausedAuthor.Pending() &&
            !CanAdmitRuntimeFrame(*world))
            return false;
        return !world->physics->HasUnsealedGpuWork() && !IsRuntimeFrameWaitingForPhysics(*world);
    };
    const auto end = m_runtimeWorlds.end();
    const auto cursor = m_runtimeWorlds.begin() + PublishedWorldSlot(m_nextRuntimeWorldId);
    const auto first = cursor == end ? m_runtimeWorlds.begin() : cursor;
    auto selected = std::find_if(first, end, eligible);
    if (selected == end) {
        selected = std::find_if(m_runtimeWorlds.begin(), first, eligible);
        if (selected == first) {
            if (serviceWorlds && physics.HasQueuedInxPhyGpuWork())
                facts.host = {0, 0, true, early};
            return facts;
        }
    }
    facts.host = {(*selected)->id, 0, true, early};
    return facts;
}

void SceneManager::ReportFailedPhysicsWorld(RuntimeWorld &world, const char *reason)
{
    const WorldExecutionScope scope(&world);
    auto &simulation = world.simulation;
    world.handle->error = reason;
    world.handle->state = "failed";
    world.handle->retirementOutcome = "failed";
    world.handle->pendingPrimary = false;
    simulation.fixedPhase = RuntimeWorld::FixedPhase::Failed;
    simulation.isPaused = true;
    simulation.isStepping = false;
    simulation.pausedStepPending = false;
    simulation.stepFrameOpen = false;
    world.frame.stepInput.reset();
    world.frame.stepLogicalFrameTarget = 0;
    world.ClearPendingFrames();
    INXLOG_ERROR("World ", world.id, " physics failed; last published Fixed ", simulation.publishedFixedStepIndex, ". ",
                 world.handle->error);
    // Keep the Scene and its last complete display available until Stop.
    RuntimeLifecycleScopeEnd lifecycleEnd{world, m_runtimeLifecycleEnd};
    CloseRuntimeFrame(false);
}

bool SceneManager::AdvanceRuntimeFrame(bool gpu, uint64_t worldId)
{
    auto *work = m_runtimeFrameWork;
    if (gpu || !work || !work->IsActive() || !work->IsAccepting() || work->ServiceRemaining() <= 0)
        return false;
    auto &physics = PhysicsWorld::Instance();
    const bool serviceWorlds = work->IsLate() || work->IsRequiredService();
    bool progressed = false;
    if (!worldId) {
        using BatchProgress = PhysicsWorld::GpuSceneBatchProgress;
        const auto batch = physics.AdvanceReadyInxPhyGpuBatch();
        if (batch == BatchProgress::None) {
            const bool dispatched = serviceWorlds && physics.DispatchQueuedInxPhyGpuWork();
            if (dispatched)
                physics.ServiceAdmittedGpuBatches();
            return dispatched;
        }
        if (batch == BatchProgress::Advanced || m_runtimeFrameWork != work || !serviceWorlds)
            return true;
        // Resume worlds whose receipt settled in this service visit.
        progressed = true;
    }
    // Serve the ready members of a native GPU batch in one owner visit. Each
    // member still owns its logical phases and the owner accounts for the
    // whole visit against the current host budget.
    const auto revision = m_publishedWorldOrderRevision;
    const size_t count = m_runtimeWorlds.size();
    size_t slot = PublishedWorldSlot(worldId);
    if (slot == count)
        slot = PublishedWorldSlot(m_nextRuntimeWorldId);
    if (slot == count)
        slot = 0;
    for (size_t remaining = count; remaining != 0; --remaining) {
        if (m_runtimeFrameWork != work || !work->IsActive() || !work->IsAccepting() || work->ServiceRemaining() <= 0)
            return progressed;
        auto *world = m_runtimeWorlds[slot].get();
        slot = slot + 1 == count ? 0 : slot + 1;
        if (!world->simulation.isPlaying || world->handle->state == "failed" || world->physics->retainingSceneTopology)
            continue;
        if (world->simulation.fixedPhase == RuntimeWorld::FixedPhase::Failed ||
            world->physics->fixedGpuPhase == PhysicsDomain::FixedGpuPhase::Failed) {
            ReportFailedPhysicsWorld(*world, "The physical step failed; stop Play before restarting the simulation");
            return true;
        }
        const bool step = world->simulation.isPaused && world->simulation.pausedStepPending;
        const bool frame = !world->simulation.isPaused &&
                           (world->frame.phase != RuntimeWorld::FramePhase::Idle || !world->frame.pending.empty());
        if (!step && !frame && !world->pausedAuthor.Pending())
            continue;
        if (world->frame.phase == RuntimeWorld::FramePhase::Idle && !world->pausedAuthor.Pending() &&
            !CanAdmitRuntimeFrame(*world))
            continue;
        const auto &admission = world->physics->nativeFixedAdmission;
        if (world->physics->HasUnsealedGpuWork())
            continue; // Finish collecting other worlds before sealing their shared work.
        if (!serviceWorlds || IsRuntimeFrameWaitingForPhysics(*world))
            continue;
        const bool nativeFixed = m_runtimeFrameBarrierTracksWorldWork && m_runtimeResultConsumerTracksWorldWork &&
                                 !world->lifecycle.HasTransformConsumers() && !world->frame.hadRuntimeLifecycleScope &&
                                 !world->lifecycle.runtimeLifecycleWorkAvailable &&
                                 !world->lifecycle.runtimePhysicsPreparationPending &&
                                 !world->lifecycle.runtimeResultConsumersPresent;
        const bool resumedFixed = nativeFixed && admission.has_value();
        const WorldExecutionScope scope(world);
        m_nextRuntimeWorldId = m_runtimeWorlds[slot]->id;
        const auto cursor = [&] {
            return std::make_tuple(
                world->frame.phase, world->frame.generation, world->frame.sceneCursor, world->frame.pending.size(),
                world->simulation.fixedPhase, world->simulation.fixedStepIndex,
                world->simulation.completedFixedStepIndex, world->simulation.publishedFixedStepIndex,
                world->simulation.runtimeFrameCount, world->simulation.pausedStepPending, world->physics->fixedGpuPhase,
                bool(world->physics->nativeEdit || world->physics->nativeTopology ||
                     world->physics->nativeTopologyQueued),
                world->physics->stepPending, world->physics->stepCompleted, world->physics->solverStarted,
                world->pausedAuthor.requested, world->pausedAuthor.published);
        };
        const auto before = cursor();
        const auto progress = work->ProgressSerial();
        bool published;
        try {
            published = ServiceCurrentWorldFrame();
        } catch (const std::exception &error) {
            if (world->simulation.fixedPhase != RuntimeWorld::FixedPhase::Failed &&
                world->physics->fixedGpuPhase != PhysicsDomain::FixedGpuPhase::Failed)
                throw;
            ReportFailedPhysicsWorld(*world, error.what());
            return true;
        }
        const bool externalProgress = work->ProgressSerial() != progress;
        if (revision != m_publishedWorldOrderRevision)
            return true;
        if (m_runtimeFrameWork != work || !work->IsAccepting())
            return progressed || published || externalProgress;
        if (published || externalProgress || cursor() != before) {
            progressed = true;
            // A script, an author publication or newly woken work may change
            // the scheduler's choices before the next World advances. When this
            // is the final World in the visit, seal and submit any queued GPU
            // physics immediately so device execution overlaps the frame.
            if ((externalProgress || (!resumedFixed && !(nativeFixed && admission))) && remaining > 1)
                return true;
        }
    }
    // The visit has finished admitting ready Worlds. Seal their shared batch
    // now and immediately submit newly admitted required batches so GPU physics
    // overlaps the rest of the host frame.
    const bool dispatched = serviceWorlds && work->IsAccepting() && physics.DispatchQueuedInxPhyGpuWork();
    if (dispatched)
        physics.ServiceAdmittedGpuBatches();
    return progressed || dispatched;
}

void SceneManager::RecordHostFrame(RuntimeWorld &world, float deltaTime, bool automaticHost)
{
    if (!world.simulation.isPlaying || world.simulation.isPaused || world.physics->retainingSceneTopology ||
        (world.scenes.loaded.empty() && !world.scenes.persistent))
        return;
    const auto *primary = GetPrimaryRuntimeWorld();
    auto input = InputManager::Instance().CaptureWorldFrame(world.id, primary ? primary->id : m_authoringWorld->id);
    const auto &simulation = world.simulation;
    // Pending Host samples describe one upcoming game frame. Keep its input
    // boundaries even after its scaled time has reached maximumDeltaTime.
    const float scaledTime = std::clamp(deltaTime * simulation.timeScale, 0.0f, simulation.maxFixedDeltaTime);
    RuntimeWorld::FrameAdmission admission{deltaTime, scaledTime, std::move(input), automaticHost};
    if (automaticHost) {
        if (!world.frame.pending.empty() && world.frame.pending.back().automaticHost) {
            auto &pending = world.frame.pending.back();
            const double previous = pending.deltaTime;
            pending.AppendAutomatic(admission, simulation.maxFixedDeltaTime);
            world.queuedAutomaticSeconds = (std::min)(world.queuedAutomaticSeconds + (pending.deltaTime - previous),
                                                      static_cast<double>(simulation.maxFixedDeltaTime));
            return;
        }
        world.queuedAutomaticSeconds =
            (std::min)(world.queuedAutomaticSeconds + scaledTime, static_cast<double>(simulation.maxFixedDeltaTime));
    } else if (!world.frame.pending.empty() && world.frame.pending.back().AppendIdenticalExplicit(admission)) {
        return;
    }
    world.frame.pending.push_back(std::move(admission));
}

bool SceneManager::CanAdmitRuntimeFrame(const RuntimeWorld &world) const noexcept
{
    // Publication in late service after DrawFrame owns the next render
    // decision. Even an early publication uses this Host's logical turn.
    if (world.physics->retainingSceneTopology || (m_runtimeHasRenderOpportunity && world.frame.awaitingRenderDecision))
        return false;
    if (WaitingForFrameDeadline(world, m_runtimeFramePeriod, m_runtimeFrameNow))
        return false;
    return !m_runtimeFrameWork || !m_runtimeFrameWork->IsActive() ||
           world.frame.automaticCompletionOpportunity != m_runtimeFrameWork->Opportunity();
}

void SceneManager::FinishRuntimeRenderOpportunity(const std::function<bool(const RuntimeWorld &)> &acceptsNextFrame)
{
    for (const auto &world : m_runtimeWorlds) {
        auto &frame = world->frame;
        if (!frame.awaitingRenderDecision || (acceptsNextFrame && !acceptsNextFrame(*world)))
            continue;
        frame.awaitingRenderDecision = false;
        if (m_runtimeFramePeriod > 0)
            frame.automaticRenderReadyTime = GameFrameClockSeconds();
    }
}

void SceneManager::AdmitRuntimeFrame(RuntimeWorld::FrameAdmission admission)
{
    auto &world = CurrentWorld();
    if (admission.automaticHost) {
        const double maxCatchup =
            (std::max)(world.simulation.fixedTimeAccumulator, static_cast<double>(world.simulation.maxFixedDeltaTime) +
                                                                  static_cast<double>(world.simulation.fixedTimeStep));
        if (world.simulation.fixedTimeAccumulator + admission.deltaTime > maxCatchup)
            admission.deltaTime = (std::max)(0.0, maxCatchup - world.simulation.fixedTimeAccumulator);
    }
    ++world.frame.generation;
    world.frame.logicMilliseconds = 0;
    world.frame.phase = RuntimeWorld::FramePhase::Input;
    world.frame.phaseScenes.clear();
    world.frame.sceneCursor = 0;
    world.frame.updateStarted = false;
    world.frame.animationStarted = false;
    world.frame.lateStarted = false;
    world.frame.hadRuntimeLifecycleScope = false;
    auto &input = InputManager::Instance();
    const auto previous = input.GetWorldExternalInput(world.id);
    AdvanceFrameTime(static_cast<float>(admission.unscaledDeltaTime), static_cast<float>(admission.deltaTime));
    world.frame.input =
        input.BeginWorldFrameInput(world.id, admission.LatestInput(), world.simulation.frameTime.frameCount);
    if (admission.automaticHost) {
        auto &frame = world.frame;
        if (m_runtimeHasRenderOpportunity && frame.lastAutomaticStart > 0) {
            const double elapsed = m_runtimeFrameNow - frame.lastAutomaticStart;
            // Count only time for which the preceding render decision was settled
            // and the next start was still gated by the configured frame cadence.
            const double ready = frame.automaticRenderReadyTime;
            const double waited =
                ready > 0 ? (std::max)(0.0, (std::min)(m_runtimeFrameNow, frame.nextAutomaticStart) - ready) : 0.0;
            if (m_runtimeFrameVSync)
                frame.vsyncWaitTotalSeconds += waited;
            frame.interval =
                GameFrameInterval{elapsed - waited, waited, frame.vsyncWaitTotalSeconds, m_runtimeFrameVSync};
        }
        frame.lastAutomaticStart = m_runtimeFrameNow;
        frame.automaticRenderReadyTime = 0;
        if (m_runtimeFramePeriod > 0) {
            auto &next = frame.nextAutomaticStart;
            // Preserve the display phase through ordinary scheduling jitter.
            // A missed interval permits only one new game frame.
            next = next > 0 && next + m_runtimeFramePeriod > m_runtimeFrameNow
                       ? next + m_runtimeFramePeriod
                       : m_runtimeFrameNow + m_runtimeFramePeriod;
        }
        if (!world.inputTimeline) {
            world.inputTimeline = std::make_unique<RuntimeWorld::InputTimeline>();
            world.inputTimeline->acceptedTime = world.simulation.fixedTimeAccumulator;
            world.inputTimeline->held = previous ? previous : admission.input;
            world.inputTimeline->latest = world.inputTimeline->held;
        }
        auto &timeline = *world.inputTimeline;
        timeline.automaticFrame = true;
        timeline.zeroScaledFrame = admission.deltaTime == 0;
        timeline.fixedInput.reset();
        const double inputStart = timeline.acceptedTime;
        std::vector<InputFrameLease> updates;
        const auto appendInput = [&](double offset, const InputFrameLease &sample, bool deliverEvents) {
            const double time = inputStart + offset;
            if (!deliverEvents && !timeline.points.empty() && !timeline.points.back().deliverEvents &&
                timeline.points.back().time == time)
                timeline.points.back().input = sample;
            else
                timeline.points.push_back({time, sample, deliverEvents});
            timeline.latest = sample;
            if (timeline.lastUpdateSource != sample->sampleIdentity) {
                updates.push_back(sample);
                timeline.lastUpdateSource = sample->sampleIdentity;
            }
        };
        appendInput(admission.firstInputTime, admission.input, admission.firstInputTime > 0);
        for (const auto &sample : admission.laterInputs)
            appendInput(sample.time, sample.input, sample.deliverEvents);
        timeline.acceptedTime += admission.deltaTime;
        // UI dispatch and Update share one logical frame. Both edges of a tap
        // can precede the final Host sample, even while game time is stopped.
        // Fixed steps still consume only the samples up to their own boundary.
        world.frame.input =
            input.ComposeWorldInput(world.id, timeline.latest, updates, world.simulation.frameTime.frameCount);
    } else {
        world.frame.ResetAutomaticTiming();
        world.inputTimeline.reset();
    }
    world.simulation.fixedTimeAccumulator += admission.deltaTime;
}

void SceneManager::BeginRuntimePhaseScenes()
{
    auto &world = CurrentWorld();
    world.frame.phaseScenes.clear();
    for (const auto &scene : world.scenes.loaded)
        if (scene)
            world.frame.phaseScenes.push_back(scene->GetWorldId());
    if (world.scenes.persistent)
        world.frame.phaseScenes.push_back(world.scenes.persistent->GetWorldId());
    world.frame.sceneCursor = 0;
}

bool SceneManager::BeginRuntimeLifecycleFrame()
{
    auto &world = CurrentWorld();
    const bool tracked = m_runtimeFrameBarrierTracksWorldWork && m_runtimeResultConsumerTracksWorldWork;
    const bool useScheduler = m_runtimeLifecycleSchedulerEnabled &&
                              (world.lifecycle.runtimeLifecycleWorkAvailable ||
                               world.lifecycle.runtimeResultConsumersPresent || (!tracked && HasPendingFixedStep()));
    if ((useScheduler || (m_runtimeLifecycleSchedulerEnabled && world.frame.hadRuntimeLifecycleScope)) &&
        !world.lifecycle.runtimeLifecycleFrameOpen) {
        world.frame.hadRuntimeLifecycleScope = true;
        world.lifecycle.runtimeLifecycleFrameOpen = true;
        if (auto callback = m_runtimeLifecycleBegin)
            callback();
    }
    return useScheduler;
}

void SceneManager::CloseRuntimeFrame(bool completed)
{
    auto &world = CurrentWorld();
    auto &frame = world.frame;
    if (completed) {
        ++world.simulation.runtimeFrameCount;
        if (world.inputTimeline && world.inputTimeline->automaticFrame && m_runtimeFrameWork &&
            m_runtimeFrameWork->IsActive()) {
            frame.automaticCompletionOpportunity = m_runtimeFrameWork->Opportunity();
            frame.awaitingRenderDecision = m_runtimeHasRenderOpportunity;
        }
    } else {
        ++frame.generation;
        frame.awaitingRenderDecision = false;
    }
    if (world.inputTimeline && world.inputTimeline->zeroScaledFrame) {
        auto &timeline = *world.inputTimeline;
        while (!timeline.points.empty() && !timeline.points.back().deliverEvents &&
               timeline.points.back().time == timeline.acceptedTime)
            timeline.points.pop_back();
        if (!timeline.held || timeline.held->sampleIdentity != timeline.latest->sampleIdentity)
            timeline.points.push_back({timeline.acceptedTime, timeline.latest, false});
    }
    frame.phase = RuntimeWorld::FramePhase::Idle;
    frame.input.reset();
    frame.phaseScenes.clear();
    frame.sceneCursor = 0;
    frame.hadRuntimeLifecycleScope = false;
}

void SceneManager::Update(float deltaTime)
{
    UpdateHostFrame(deltaTime);
    UpdateCurrentWorld(deltaTime);
}

void SceneManager::UpdateHostFrame(float deltaTime)
{
    const InputReadScope hostInput({}, 0);
    m_lastFrameProfile = {};

#if !defined(INFERNUX_RUNTIME_MINIMAL_HOST)
    auto t0 = ProfileClock::now();
    UpdateCapturedEditorCamera(m_editorCamera, deltaTime);
    m_lastFrameProfile.editorCameraMs += ProfileMsSince(t0);
#else
    (void)deltaTime;
#endif
}

void SceneManager::UpdateCurrentWorld(float deltaTime)
{
    const WorldExecutionScope worldScope(&CurrentWorld());
    auto &world = CurrentWorld();
    if (!ServicePausedAuthorPresentation())
        return;
    const InputReadScope hostInput({}, 0);
    const auto admittedState = GetSimulationState();
    auto t0 = ProfileClock::now();
    if (world.simulation.pausedStepPending && world.simulation.isPlaying && world.simulation.isPaused) {
        ContinuePausedStep();
        return;
    }

    if (!world.simulation.isPlaying && !world.scenes.loaded.empty()) {
        const bool useRuntimeScheduler =
            m_runtimeLifecycleSchedulerEnabled && world.lifecycle.runtimeLifecycleWorkAvailable;
        if (useRuntimeScheduler) {
            world.lifecycle.runtimeLifecycleFrameOpen = true;
            if (auto callback = m_runtimeLifecycleBegin)
                callback();
        }

        t0 = ProfileClock::now();
        for (const auto &scene : world.scenes.loaded) {
            if (GetSimulationState() != admittedState)
                return;
            if (scene)
                scene->EditorUpdate(deltaTime);
        }
        m_lastFrameProfile.editorUpdateMs += ProfileMsSince(t0);

        if (useRuntimeScheduler && (world.lifecycle.runtimeLifecycleUpdateCount > 0 ||
                                    world.lifecycle.runtimeLifecycleAnimationUpdateCount > 0 ||
                                    world.lifecycle.runtimeLifecycleLateUpdateCount > 0)) {
            if (auto callback = m_runtimeLifecycleEditorUpdate)
                callback(deltaTime);
        }
        if (GetSimulationState() != admittedState)
            return;
    }

    RecordHostFrame(world, deltaTime);
    ContinueRuntimeUpdate();
}

void SceneManager::ContinueRuntimeUpdate()
{
    if (!ServicePausedAuthorPresentation())
        return;
    auto &world = CurrentWorld();
    if (!world.simulation.isPlaying || (world.simulation.isPaused && !world.simulation.isStepping) ||
        !CanContinueRuntimeFrame())
        return;
    if (world.frame.phase == RuntimeWorld::FramePhase::Idle) {
        if (world.frame.pending.empty() || !CanAdmitRuntimeFrame(world))
            return;
        auto &pending = world.frame.pending.front();
        RuntimeWorld::FrameAdmission admission;
        if (pending.explicitFrames > 1) {
            --pending.explicitFrames;
            admission = pending;
            admission.explicitFrames = 1;
        } else {
            admission = std::move(pending);
            world.frame.pending.pop_front();
        }
        if (admission.automaticHost)
            world.queuedAutomaticSeconds = (std::max)(0.0, world.queuedAutomaticSeconds - admission.deltaTime);
        AdmitRuntimeFrame(std::move(admission));
    }
    if (world.frame.phase == RuntimeWorld::FramePhase::Ready ||
        world.frame.phase == RuntimeWorld::FramePhase::Complete ||
        world.frame.phase == RuntimeWorld::FramePhase::Publish || world.frame.phase == RuntimeWorld::FramePhase::Late)
        return;
    const InputReadScope inputScope(world.frame.input, world.id);
    const auto admittedState = GetSimulationState();
    if (world.frame.phase == RuntimeWorld::FramePhase::Input) {
        world.frame.phase = RuntimeWorld::FramePhase::Fixed;
        if (auto callback = m_runtimeInput)
            callback();
        if (GetSimulationState() != admittedState || !CanContinueRuntimeFrame())
            return;
    }
    for (const auto &scene : world.scenes.loaded) {
        if (!CanContinueRuntimeFrame())
            return;
        if (scene)
            scene->ProcessPendingStarts();
        if (GetSimulationState() != admittedState)
            return;
    }
    if (world.scenes.persistent)
        world.scenes.persistent->ProcessPendingStarts();
    if (GetSimulationState() != admittedState || !CanContinueRuntimeFrame())
        return;
    const bool useRuntimeScheduler = BeginRuntimeLifecycleFrame();
    if (GetSimulationState() != admittedState)
        return;
    if (world.frame.phase == RuntimeWorld::FramePhase::Fixed) {
        while (HasPendingFixedStep() || world.simulation.fixedTimeAccumulator >= world.simulation.fixedTimeStep) {
            if (!CanContinueRuntimeFrame() || !RunFixedSimulationStep(useRuntimeScheduler, admittedState))
                return;
        }
        world.frame.phase = RuntimeWorld::FramePhase::Update;
        BeginRuntimePhaseScenes();
        EmitRuntimeFrameBarrier(RuntimeFrameBarrier::TransformResolve);
        if (GetSimulationState() != admittedState)
            return;
    }
    if (world.frame.phase != RuntimeWorld::FramePhase::Update || !CanContinueRuntimeFrame())
        return;
    const RuntimeLogicPhaseProfile phaseProfile{world.frame, m_lastFrameProfile.gameplayUpdateMs};
    if (!world.frame.updateStarted) {
        world.frame.updateStarted = true;
        if (useRuntimeScheduler && world.lifecycle.runtimeLifecycleUpdateCount > 0)
            if (auto callback = m_runtimeLifecycleUpdate)
                callback(world.simulation.frameTime.deltaTime);
    }
    if (GetSimulationState() != admittedState || !RuntimeResultsReady(RuntimeFrameBarrier::UpdateScript))
        return;
    while (world.frame.sceneCursor < world.frame.phaseScenes.size()) {
        if (!CanContinueRuntimeFrame())
            return;
        if (auto *scene = GetSceneByWorldId(world.frame.phaseScenes[world.frame.sceneCursor]))
            scene->Update(world.simulation.frameTime.deltaTime);
        if (GetSimulationState() != admittedState || !CanContinueRuntimeFrame())
            return;
        ++world.frame.sceneCursor;
    }
    if (!TransformECSStore::Instance().IsFrameCacheActive())
        FlushPersistentPromotions();
    world.frame.phase = RuntimeWorld::FramePhase::Late;
    BeginRuntimePhaseScenes();
}

void SceneManager::EnsurePhysicsQueriesCurrent()
{
    auto &world = CurrentWorld();
    if (HasPendingFixedStep() && !world.simulation.fixedExecuting) {
        PhysicsWorld::Instance().CompletePendingStep();
    }
    if (world.scenes.loaded.empty() && !world.scenes.persistent)
        return;
    FlushPendingBroadphase();
    // Outside an advancing Play, author moves are zero-dt teleports.
    const auto &simulation = world.simulation;
    const bool advancing = simulation.isPlaying && (!simulation.isPaused || simulation.isStepping);
    SyncCollidersToPhysics(advancing ? GetFixedTimeStep() : 0.0f);
}

void SceneManager::ContinueRuntimeLateUpdate()
{
    if (CurrentWorld().pausedAuthor.Pending())
        return;
    auto &world = CurrentWorld();
    if (!world.simulation.isPlaying || (world.simulation.isPaused && !world.simulation.isStepping) ||
        world.frame.phase != RuntimeWorld::FramePhase::Late || HasPendingFixedStep() || !CanContinueRuntimeFrame())
        return;
    const InputReadScope inputScope(world.frame.input, world.id);
    const auto admittedState = GetSimulationState();
    for (const auto &scene : world.scenes.loaded) {
        if (!CanContinueRuntimeFrame())
            return;
        if (scene)
            scene->ProcessPendingStarts();
        if (GetSimulationState() != admittedState)
            return;
    }
    if (world.scenes.persistent)
        world.scenes.persistent->ProcessPendingStarts();
    if (GetSimulationState() != admittedState || !CanContinueRuntimeFrame())
        return;
    const bool useRuntimeScheduler = BeginRuntimeLifecycleFrame();
    if (GetSimulationState() != admittedState)
        return;
    const RuntimeLogicPhaseProfile phaseProfile{world.frame, m_lastFrameProfile.lateUpdateMs};
    if (!world.frame.animationStarted) {
        world.frame.animationStarted = true;
        EmitRuntimeFrameBarrier(RuntimeFrameBarrier::AnimationEvaluation);
    }
    if (GetSimulationState() != admittedState || !RuntimeResultsReady(RuntimeFrameBarrier::AnimationEvaluation))
        return;
    if (!world.frame.lateStarted) {
        world.frame.lateStarted = true;
        if (useRuntimeScheduler && world.lifecycle.runtimeLifecycleLateUpdateCount > 0)
            if (auto callback = m_runtimeLifecycleLateUpdate)
                callback(world.simulation.frameTime.deltaTime);
    }
    if (GetSimulationState() != admittedState || !RuntimeResultsReady(RuntimeFrameBarrier::LateScript))
        return;
    while (world.frame.sceneCursor < world.frame.phaseScenes.size()) {
        if (!CanContinueRuntimeFrame())
            return;
        if (auto *scene = GetSceneByWorldId(world.frame.phaseScenes[world.frame.sceneCursor]))
            scene->LateUpdate(world.simulation.frameTime.deltaTime);
        if (GetSimulationState() != admittedState || !CanContinueRuntimeFrame())
            return;
        ++world.frame.sceneCursor;
    }
    if (!TransformECSStore::Instance().IsFrameCacheActive())
        FlushPersistentPromotions();
    world.frame.phase = RuntimeWorld::FramePhase::Ready;
}

void SceneManager::LateUpdate(float deltaTime)
{
    const WorldExecutionScope worldScope(&CurrentWorld());
    ContinueRuntimeLateUpdate();
    if (!HasPendingFixedStep())
        PublishSkeletonPoses();
#if !defined(INFERNUX_RUNTIME_MINIMAL_HOST)
    const auto start = ProfileClock::now();
    AudioEngine::Instance().Update(deltaTime);
    m_lastFrameProfile.audioMs += ProfileMsSince(start);
#else
    (void)deltaTime;
#endif
}

void SceneManager::FinalizeRuntimeTransforms(bool completed)
{
    const ScenePhaseTimer timer{IsOwnerThreadOrUnset() ? &m_lastFrameProfile.finalizeTransformsMs : nullptr};
    auto &world = CurrentWorld();
    const auto admittedState = GetSimulationState();
    if (completed)
        PublishSkeletonPoses();
    if (TransformECSStore::Instance().IsFrameCacheActive()) {
        if (TransformECSStore::Instance().EndFrameCache())
            PublishPhysicsTransformsToRenderer();
    } else if (completed) {
        FlushPersistentPromotions();
        for (const auto &scene : world.scenes.loaded)
            if (scene)
                TransformECSStore::Instance().SyncSceneWorldMatrices(scene.get());
        if (world.scenes.persistent)
            TransformECSStore::Instance().SyncSceneWorldMatrices(world.scenes.persistent.get());
    }
    PublishAuthoredTransformsToPhysics();
    if (completed && world.physics->cpuScene)
        PublishSkeletonPoses();
    if (completed || !world.simulation.isPlaying) {
        EmitRuntimeFrameBarrier(RuntimeFrameBarrier::FinalTransformResolve);
        if (GetSimulationState() == admittedState)
            EmitRuntimeFrameBarrier(RuntimeFrameBarrier::AnimationTimeline);
    }
}

bool SceneManager::IsRuntimeFrameWaitingForPhysics(const RuntimeWorld &world) const
{
    const auto &physics = *world.physics;
    const auto &owner = PhysicsWorld::Instance();
    if (!owner.HasRunningGpuFixed(physics) || !world.simulation.isPlaying ||
        (world.simulation.isPaused && !world.simulation.pausedStepPending) || world.pausedAuthor.Pending() ||
        world.lifecycle.runtimeLifecycleFrameOpen || world.stores.transforms->IsFrameCacheActive() ||
        world.frame.phase != RuntimeWorld::FramePhase::Fixed ||
        world.simulation.fixedPhase != RuntimeWorld::FixedPhase::Integration || !physics.stepPending ||
        physics.stepCompleted || !physics.solverStarted ||
        physics.fixedGpuPhase != PhysicsDomain::FixedGpuPhase::Solver ||
        physics.stepEpoch != world.simulation.simulationEpoch || physics.stepIndex != world.simulation.fixedStepIndex ||
        !world.scenes.pendingPersistentRootIds.empty())
        return false;
    const auto maintenance = [](const Scene *scene) {
        return scene && (!scene->m_pendingStartComponentIds.empty() || !scene->m_pendingDestroy.empty() ||
                         scene->HasPendingPyComponents());
    };
    if (maintenance(world.scenes.persistent.get()) ||
        std::any_of(world.scenes.loaded.begin(), world.scenes.loaded.end(),
                    [&](const auto &scene) { return maintenance(scene.get()); }))
        return false;
    return !owner.HasDomainControl(*world.physics);
}

bool SceneManager::ServiceCurrentWorldFrame()
{
    auto &world = CurrentWorld();
    if (world.physics->retainingSceneTopology)
        return false;
    const bool pausedAuthorPending = world.pausedAuthor.Pending();
    if (!ServicePausedAuthorPresentation())
        return false;
    if (world.simulation.isPaused && !world.simulation.pausedStepPending)
        return false;
    if (pausedAuthorPending && IsRuntimeFrameWaitingForPhysics(world))
        return false;
    RuntimeLifecycleScopeEnd lifecycleEnd{world, m_runtimeLifecycleEnd};
    TransformECSStore::Instance().BeginFrameCache();
    if (world.simulation.pausedStepPending && world.simulation.isPaused) {
        const auto completed = world.simulation.runtimeFrameCount;
        ContinuePausedStep();
        if (&world != GetPrimaryRuntimeWorld())
            FinishStepPresentation(true);
        return world.simulation.runtimeFrameCount != completed;
    }
    ContinueRuntimeUpdate();
    ContinueRuntimeLateUpdate();
    const bool published = EndRuntimeFrame(false);
    if (&world != GetPrimaryRuntimeWorld())
        FinishStepPresentation(true);
    return published;
}

void SceneManager::ServiceRuntimeFrames(FrameWorkOwner &work, float hostDeltaTime, bool explicitDelta,
                                        GameFramePacing pacing, bool hasRenderOpportunity)
{
    m_runtimeContinuationNanoseconds = 0;
    BindRuntimeFrameWork(work);
    m_runtimeHasRenderOpportunity = hasRenderOpportunity;
    const double framePeriod = !explicitDelta && pacing.framesPerSecond > 0 ? 1.0 / pacing.framesPerSecond : 0;
    if (framePeriod != m_runtimeFramePeriod || pacing.verticalSync != m_runtimeFrameVSync) {
        for (const auto &world : m_runtimeWorlds) {
            if (framePeriod != m_runtimeFramePeriod)
                world->frame.nextAutomaticStart = 0;
            world->frame.ResetAutomaticTiming();
        }
        m_runtimeFramePeriod = framePeriod;
        m_runtimeFrameVSync = pacing.verticalSync;
    }
    if (!explicitDelta && (hasRenderOpportunity || framePeriod > 0))
        m_runtimeFrameNow = GameFrameClockSeconds();
    if (!work.IsAccepting())
        return;
    FrameWorkOwner::Scope accounting(work);
    if (!hasRenderOpportunity)
        CollectRetiredRuntimeWorlds();
    if (!work.IsAccepting())
        return;
    UpdateHostFrame(hostDeltaTime);
    const auto consumeDelta = [&](RuntimeWorld &world) {
        auto &simulation = world.simulation;
        if (!explicitDelta)
            return ConsumeFrameDeltaTime(world, hostDeltaTime);
        simulation.resetDeltaTimeOnNextFrame = false;
        simulation.deltaResetHostOpportunity = 0;
        return hostDeltaTime;
    };
#if !defined(INFERNUX_RUNTIME_MINIMAL_HOST)
    const auto audioStart = ProfileClock::now();
    AudioEngine::Instance().Update(hostDeltaTime);
    m_lastFrameProfile.audioMs += ProfileMsSince(audioStart);
#endif
    if (m_runtimeWorlds.empty()) {
        if (m_activeManagementSession)
            return; // An empty Play collection still owns its live preparation source.
        const WorldExecutionScope authorScope(m_authoringWorld.get());
        TransformECSStore::Instance().BeginFrameCache();
        UpdateCurrentWorld(consumeDelta(*m_authoringWorld));
        EndRuntimeFrame(false);
        return;
    }
    double requiredPeriod = (std::numeric_limits<double>::max)();
    bool initialGpuTopologyPending = false;
    const auto prepareInitialFixed = [&](RuntimeWorld &world) {
        const WorldExecutionScope scope(&world);
        auto &physics = PhysicsWorld::Instance();
        try {
            return physics.PrepareInitialGpuFixed();
        } catch (const std::exception &error) {
            // Initial topology precedes the admitted Fixed step and its failure boundary.
            physics.FailStep(*world.physics);
            ReportFailedPhysicsWorld(world, error.what());
            return true;
        }
    };
    for (const auto &world : m_runtimeWorlds) {
        auto &simulation = world->simulation;
        auto &presentation = simulation.scenePresentation;
        if (presentation != RuntimeWorld::ScenePresentation::Inactive) {
            const WorldExecutionScope scope(world.get());
            if (presentation == RuntimeWorld::ScenePresentation::Capture) {
                if (hasRenderOpportunity) {
                    const auto revision = m_publishedWorldOrderRevision;
                    const bool published = m_runtimeFramePublication(*world);
                    if (revision != m_publishedWorldOrderRevision)
                        return;
                    if (published)
                        presentation = RuntimeWorld::ScenePresentation::AwaitPixels;
                }
                continue;
            }
            if (!m_runtimeFramePresentation(*world))
                continue;
            presentation = RuntimeWorld::ScenePresentation::Inactive;
            ResetFrameDelta();
        }
        if (simulation.isPlaying && !simulation.isPaused) {
            requiredPeriod = (std::min)(requiredPeriod, static_cast<double>(simulation.fixedTimeStep));
            if (!explicitDelta && simulation.runtimeFrameCount == 0 && simulation.fixedStepIndex == 0 &&
                world->frame.phase == RuntimeWorld::FramePhase::Idle && world->frame.pending.empty()) {
                // Initial layout and pipeline preparation belongs to scene
                // loading. Start recording wall time once Fixed can run.
                if (!prepareInitialFixed(*world)) {
                    initialGpuTopologyPending = true;
                    continue;
                }
            }
        } else if (simulation.isPlaying && simulation.pausedStepPending) {
            requiredPeriod = (std::min)(requiredPeriod, static_cast<double>(simulation.fixedTimeStep));
        }
        RecordHostFrame(*world, consumeDelta(*world), !explicitDelta);
    }
    // Admit ready gameplay dependencies within one logical period. A GPU
    // ticket can still defer to the next Host. All spent time is shared with
    // late service.
    uint64_t requiredNanoseconds = 0;
    if (requiredPeriod != (std::numeric_limits<double>::max)()) {
        if (hasRenderOpportunity || explicitDelta) {
            for (const auto &world : m_runtimeWorlds) {
                if (world->simulation.isPlaying) {
                    requiredPeriod =
                        (std::max)(requiredPeriod, static_cast<double>(world->simulation.maxFixedDeltaTime) * 2.0);
                }
            }
            requiredPeriod = (std::max)(requiredPeriod, 0.25);
        } else if (pacing.framesPerSecond > 0.0f) {
            requiredPeriod = (std::min)(requiredPeriod, 1.0 / pacing.framesPerSecond);
        }
        constexpr auto maxNanoseconds = (std::numeric_limits<int64_t>::max)();
        const double nanoseconds = requiredPeriod * 1'000'000'000.0;
        requiredNanoseconds = nanoseconds < maxNanoseconds ? static_cast<uint64_t>(nanoseconds) : maxNanoseconds;
    }
    const FrameWorkOwner::RequiredHostAllowanceScope required(work, requiredNanoseconds);
    work.Wake(m_runtimeFrameSource);
    auto &physics = PhysicsWorld::Instance();
    if (initialGpuTopologyPending)
        (void)physics.DispatchQueuedInxPhyGpuWork();
    physics.ServiceAdmittedGpuBatches();
    bool pending = work.AdvanceRequired(m_runtimeFrameSource, [] { return FrameGpuAvailability::Ready; });
    physics.ServiceAdmittedGpuBatches();
    // Explicit stepping must finish the requested interval. In normal Play the
    // late continuation can retire this submission after graphics and editor input.
    if (pending && explicitDelta) {
        using Clock = std::chrono::steady_clock;
        const auto deadline = Clock::now() + std::chrono::milliseconds(250);
        while (pending && work.IsAccepting()) {
            const auto now = Clock::now();
            if (now >= deadline)
                break;
            const auto remainingNs =
                static_cast<uint64_t>(std::chrono::duration_cast<std::chrono::nanoseconds>(deadline - now).count());
            {
                const ScenePhaseTimer timer{&m_lastFrameProfile.gpuFixedWaitMs};
                if (!physics.WaitForSubmittedFixedBatch((std::min)(remainingNs, uint64_t{50'000'000})))
                    break;
            }
            physics.ServiceAdmittedGpuBatches();
            const auto progress = work.ProgressSerial();
            pending = work.AdvanceRequired(m_runtimeFrameSource, [] { return FrameGpuAvailability::Ready; });
            physics.ServiceAdmittedGpuBatches();
            if (work.ProgressSerial() == progress && !physics.HasReadyInxPhyGpuBatch())
                break;
        }
    }
    if (pending)
        m_runtimeContinuationNanoseconds = requiredNanoseconds;
}

void SceneManager::ContinueRuntimeFrames(FrameWorkOwner &work, std::chrono::steady_clock::time_point pacingDeadline,
                                         bool graphicsOpportunityUnused, bool gameAwaitingDesktop)
{
    const auto allowance = std::exchange(m_runtimeContinuationNanoseconds, 0);
    if (!allowance || m_runtimeFrameWork != &work || !work.IsAccepting())
        return;
    // Pick up receipts that settled while graphics was recorded. Reuse this
    // Host's allowance and admissions so callbacks and Fixed are never replayed.
    const FrameWorkOwner::RequiredHostAllowanceScope required(work, allowance);
    auto &physics = PhysicsWorld::Instance();
    const auto advance = [&] {
        physics.ServiceAdmittedGpuBatches();
        return work.AdvanceRequired(m_runtimeFrameSource, [] { return FrameGpuAvailability::Ready; });
    };
    using Clock = std::chrono::steady_clock;
    const bool yieldToPublication = graphicsOpportunityUnused && pacingDeadline == Clock::time_point{} &&
                                    static_cast<bool>(m_runtimeFramePublication);
    const auto completedFrames = [&] {
        uint64_t count = 0;
        for (const auto &world : m_runtimeWorlds)
            count += world->simulation.runtimeFrameCount;
        return count;
    };
    const auto publishedBefore = yieldToPublication ? completedFrames() : 0;
    const auto publicationReady = [&] { return yieldToPublication && completedFrames() != publishedBefore; };

    const bool postRenderExtraction =
        work.IsActive() && work.Opportunity() != 0 && m_lastRenderExtractionOpportunity == work.Opportunity();
    const auto hasPlayingFixedInFlight = [&] {
        for (const auto &world : m_runtimeWorlds) {
            if (world->simulation.isPlaying && !world->simulation.isPaused &&
                world->frame.phase != RuntimeWorld::FramePhase::Idle)
                return true;
        }
        return false;
    };

    // Give an uncapped renderer its next opportunity as soon as a world can
    // supply a new snapshot. Before RenderExtraction we return immediately so
    // CPU graphics recording overlaps GPU physics; after RenderExtraction we
    // retire in-flight GPU Fixed step(s) within this opportunity rather than
    // stranding catch-up steps across multiple display intervals.
    bool pending = advance();
    if (!pending || publicationReady()) {
        if (pending)
            m_runtimeContinuationNanoseconds = allowance;
        return;
    }
    const auto start = Clock::now();
    const bool drainSubmittedGpuFixed = postRenderExtraction && hasPlayingFixedInFlight();
    if (pacingDeadline == Clock::time_point{}) {
        if (!graphicsOpportunityUnused && !drainSubmittedGpuFixed) {
            m_runtimeContinuationNanoseconds = allowance;
            return;
        }
        pacingDeadline = drainSubmittedGpuFixed ? (start + std::chrono::milliseconds(8)) : Clock::time_point::max();
    } else if (drainSubmittedGpuFixed && !gameAwaitingDesktop) {
        // Only extend the host's short poll when the next desktop recording
        // is not already owed a Game image from the previous simulation step.
        pacingDeadline = (std::max)(pacingDeadline, start + std::chrono::milliseconds(8));
    }
    if (start >= pacingDeadline) {
        m_runtimeContinuationNanoseconds = allowance;
        return;
    }
    const auto deadline =
        start + std::min(pacingDeadline - start,
                         std::chrono::duration_cast<Clock::duration>(std::chrono::nanoseconds(allowance)));
    while (pending && work.IsAccepting()) {
        if (drainSubmittedGpuFixed && !hasPlayingFixedInFlight())
            break;
        const auto now = Clock::now();
        if (now >= deadline)
            break;
        const auto remaining = std::chrono::duration_cast<std::chrono::nanoseconds>(deadline - now).count();
        {
            const ScenePhaseTimer timer{&m_lastFrameProfile.gpuFixedWaitMs};
            if (!physics.WaitForSubmittedFixedBatch(static_cast<uint64_t>(remaining)))
                break;
        }
        const auto progress = work.ProgressSerial();
        pending = advance();
        if (work.ProgressSerial() == progress || publicationReady())
            break;
    }
    if (pending)
        m_runtimeContinuationNanoseconds = allowance;
}

void SceneManager::CompleteRuntimeFrame()
{
    auto &world = CurrentWorld();
    const auto admittedState = GetSimulationState();
    if (world.frame.phase == RuntimeWorld::FramePhase::Ready ||
        world.frame.phase == RuntimeWorld::FramePhase::Complete ||
        world.frame.phase == RuntimeWorld::FramePhase::Publish)
        BeginRuntimeLifecycleFrame();
    if (GetSimulationState() != admittedState)
        return;
    const bool completedThisOpportunity =
        world.inputTimeline && world.inputTimeline->automaticFrame && m_runtimeFrameWork &&
        m_runtimeFrameWork->IsActive() &&
        world.frame.automaticCompletionOpportunity == m_runtimeFrameWork->Opportunity();
    if (world.frame.phase == RuntimeWorld::FramePhase::Ready && !completedThisOpportunity &&
        CanContinueRuntimeFrame() && RuntimeResultsReady(RuntimeFrameBarrier::RenderExtraction) &&
        GetSimulationState() == admittedState)
        world.frame.phase = RuntimeWorld::FramePhase::Complete;
}

void SceneManager::EndFrame(bool completeStep)
{
    EndRuntimeFrame(completeStep);
}

bool SceneManager::EndRuntimeFrame(bool completeStep)
{
    const WorldExecutionScope worldScope(&CurrentWorld());
    auto &world = CurrentWorld();
    if (world.pausedAuthor.Pending())
        return false;
    const InputReadScope inputScope(world.frame.input, world.id);
    const auto admittedState = GetSimulationState();
    // Publication and every required consumer run inside this Host's native
    // lifecycle scope. Even a pending publication closes that scope below.
    RuntimeLifecycleScopeEnd lifecycleEnd{world, m_runtimeLifecycleEnd};
    if (m_runtimeFrameWork && !m_runtimeFrameWork->IsAccepting())
        return false;
    CompleteRuntimeFrame();
    if (GetSimulationState() != admittedState)
        return false;
    const bool completed = world.frame.phase == RuntimeWorld::FramePhase::Complete;
    if (completed)
        world.frame.phase = RuntimeWorld::FramePhase::Publish;
    if (world.frame.phase != RuntimeWorld::FramePhase::Idle || !world.simulation.isPlaying)
        FinalizeRuntimeTransforms(completed);
    if (GetSimulationState() != admittedState)
        return false;
    EmitRuntimeFrameBarrier(RuntimeFrameBarrier::PendingDestroy);
    if (GetSimulationState() != admittedState)
        return false;
    if (!world.scenes.loaded.empty() || world.scenes.persistent) {
        const auto t0 = ProfileClock::now();
        // Callbacks can synchronously replace the scene graph.
        std::vector<uint64_t> scenes;
        for (const auto &scene : world.scenes.loaded)
            if (scene)
                scenes.push_back(scene->GetWorldId());
        if (world.scenes.persistent)
            scenes.push_back(world.scenes.persistent->GetWorldId());
        for (uint64_t id : scenes) {
            if (auto *scene = GetSceneByWorldId(id))
                scene->ProcessPendingDestroys();
            if (GetSimulationState() != admittedState)
                return false;
        }
        FlushPersistentPromotions();
        if (IsOwnerThreadOrUnset())
            m_lastFrameProfile.endFrameMs += ProfileMsSince(t0);
    }
    const bool published = TryPublishRuntimeFrame();
    FinishStepPresentation(completeStep);
    return published;
}

void SceneManager::SyncCollidersToPhysics(float fixedDeltaTime)
{
    auto &world = CurrentWorld();
    TransformECSStore::PhysicsPoseReadScope authored(TransformECSStore::Instance());
    // FixedUpdate may have authored cached poses. They must reach physics
    // before the solver, rather than waiting for the end-of-frame commit.
    TransformECSStore::Instance().ConsumeAuthoredPoseWrites([](Transform *transform, bool rotationAuthored) {
        PhysicsECSStore::Instance().MarkAuthoredHierarchyDirty(transform->GetGameObject(), rotationAuthored);
    });
    auto &store = PhysicsECSStore::Instance();
    const auto &dirtyColliders = store.ConsumeDirtyActors(world);
    const bool onOwner = IsOwnerThreadOrUnset();
    if (onOwner)
        m_lastFrameProfile.colliderSyncCandidates += static_cast<double>(dirtyColliders.size());
    static thread_local std::vector<PhysicsBodyPoseUpdate> staticPoseBatch;
    staticPoseBatch.clear();
    staticPoseBatch.reserve(dirtyColliders.size());

    for (const auto handle : dirtyColliders) {
        if (!store.IsValid(handle))
            continue;
        const auto &actor = store.GetActor(handle);
        if (!actor.owner || !IsRuntimeScene(actor.owner->GetScene()))
            continue;
        const bool profilesRigidbodySync = onOwner && actor.rigidbody && actor.rigidbody->IsEnabled();
        const auto syncStart = profilesRigidbodySync ? ProfileClock::now() : ProfileClock::time_point{};
        store.SyncActorTransform(handle, fixedDeltaTime, &staticPoseBatch);
        if (profilesRigidbodySync)
            m_lastFrameProfile.syncExternalMovesMs += ProfileMsSince(syncStart);
    }
    PhysicsWorld::Instance().SetBodyPositionsBatch(staticPoseBatch);
}

void SceneManager::PublishAuthoredTransformsToPhysics()
{
    auto &world = CurrentWorld();
    if (HasPendingFixedStep())
        return; // The retained step owns its original synchronization boundary and dt.
    // Runtime persistence is committed only after the Transform frame cache
    // has flushed. Moving a root while that cache still names the authored
    // Scene would otherwise make EndFrameCache skip its dirty slots.
    FlushPersistentPromotions();
    if (world.scenes.persistent)
        TransformECSStore::Instance().SyncSceneWorldMatrices(world.scenes.persistent.get());

    auto &store = PhysicsECSStore::Instance();
    if (world.scenes.loaded.empty() && !world.scenes.persistent)
        return;

    // Transform writes performed by Update/LateUpdate are collected by the
    // frame cache. Publish them once, after the cache commits, instead of
    // synchronizing on every property setter. This preserves high-FPS editor
    // performance while preventing Rigidbody interpolation from restoring an
    // older pose on the following frame.
    if (store.HasDirtyColliders(world)) {
        FlushPendingBroadphase();
        SyncCollidersToPhysics(0.0f);
    }
    // Ordinary child meshes can change without dirtying a physical actor.
    // Admit their export after authored local channels have been committed.
    PhysicsWorld::Instance().RefreshRenderPoses();
}

bool SceneManager::CanBatchResidentFixedTicks(RuntimeWorld &world)
{
    const auto &lifecycle = world.lifecycle;
    if (!world.physics->UsesGpu() || !m_runtimeFrameWork || !m_runtimeFrameWork->IsActive() ||
        world.physics->gpuObservedJointCount != 0 || lifecycle.runtimeLifecycleFixedUpdateCount > 0 ||
        lifecycle.runtimePhysicsPreparationPending || lifecycle.runtimeResultConsumersPresent ||
        (m_runtimeResultConsumer && !m_runtimeResultConsumerTracksWorldWork) ||
        (m_runtimeFrameBarrier && (!m_runtimeFrameBarrierTracksWorldWork || lifecycle.HasTransformConsumers())))
        return false;

    const auto hasFixedObserver = [](Scene *scene) {
        if (!scene)
            return false;
        scene->RebuildRuntimeLifecycleObjectCaches();
        return !scene->m_fixedUpdateObjects.empty();
    };
    for (const auto &scene : world.scenes.loaded)
        if (hasFixedObserver(scene.get()))
            return false;
    return !hasFixedObserver(world.scenes.persistent.get());
}

uint32_t SceneManager::ResidentFixedTickLimit(RuntimeWorld &world)
{
    const auto &simulation = world.simulation;
    const float dt = simulation.admittedFixedDeltaTime;
    const double due = simulation.fixedTimeAccumulator / dt;
    if (due < 2.0 || !CanBatchResidentFixedTicks(world))
        return 1;

    // A resident window may consume already-admitted time up to the next
    // input sample. The shared GPU runtime clips it to the measured cost
    // of the indivisible submission before touching any world state.
    const auto *timeline = world.inputTimeline.get();
    double limit = (std::min)(due, double((std::numeric_limits<uint32_t>::max)()));
    if (timeline && timeline->automaticFrame && !timeline->points.empty()) {
        const double timeUntilInput = timeline->points.front().time - timeline->fixedTime;
        limit = (std::clamp)(std::ceil(timeUntilInput / dt), 1.0, limit);
    }
    return static_cast<uint32_t>(limit);
}

bool SceneManager::RunFixedSimulationStep(bool useRuntimeScheduler, const SimulationState &admittedState)
{
    const WorldExecutionScope worldScope(&CurrentWorld());
    auto &world = CurrentWorld();
    if (world.simulation.fixedPhase == RuntimeWorld::FixedPhase::Failed)
        throw std::runtime_error("the physical step failed; stop Play before restarting the simulation");
    if (world.inputTimeline && world.inputTimeline->automaticFrame &&
        world.simulation.fixedPhase == RuntimeWorld::FixedPhase::Idle) {
        auto &timeline = *world.inputTimeline;
        std::vector<InputFrameLease> events;
        while (!timeline.points.empty() && timeline.points.front().time <= timeline.fixedTime) {
            auto sample = std::move(timeline.points.front().input);
            const bool deliverEvents = timeline.points.front().deliverEvents;
            timeline.points.pop_front();
            if (deliverEvents && timeline.lastFixedSource != sample->sampleIdentity) {
                events.push_back(sample);
            }
            timeline.lastFixedSource = sample->sampleIdentity;
            timeline.held = std::move(sample);
        }
        timeline.fixedInput = InputManager::Instance().ComposeWorldInput(world.id, timeline.held, events,
                                                                         world.simulation.frameTime.frameCount);
    }
    const InputReadScope fixedInputScope(world.inputTimeline && world.inputTimeline->automaticFrame
                                             ? world.inputTimeline->fixedInput
                                             : world.frame.input,
                                         world.id);
    FixedSimulationExecutionScope executionScope(world.simulation.fixedExecuting);
    const auto validWorld = [&] {
        return world.simulation.simulationEpoch == std::get<0>(admittedState) && world.simulation.isPlaying &&
               world.simulation.fixedPhase != RuntimeWorld::FixedPhase::Idle;
    };
    const auto current = [&] { return validWorld() && GetSimulationState() == admittedState; };
    if (world.simulation.fixedPhase == RuntimeWorld::FixedPhase::Idle) {
        world.simulation.admittedFixedDeltaTime = world.simulation.fixedTimeStep;
        world.simulation.fixedHasPhysics = false;
        ++world.simulation.fixedStepIndex;
        auto *stepTiming = FindOrCreateFixedStepTiming(world, world.simulation.fixedStepIndex);
        const uint64_t admittedNs = GameFrameClockNanoseconds();
        stepTiming->admittedNs = admittedNs;
        stepTiming->fixedUpdateStartNs = admittedNs;
        world.simulation.fixedTime += static_cast<double>(world.simulation.admittedFixedDeltaTime);
        world.simulation.admittedFixedUnscaledDeltaTime =
            world.simulation.timeScale > 0.0f
                ? static_cast<double>(world.simulation.admittedFixedDeltaTime / world.simulation.timeScale)
                : 0.0;
        world.simulation.fixedUnscaledTime += world.simulation.admittedFixedUnscaledDeltaTime;
        world.simulation.fixedSceneWorlds.clear();
        for (const auto &scene : world.scenes.loaded)
            if (scene)
                world.simulation.fixedSceneWorlds.push_back(scene->GetWorldId());
        if (world.scenes.persistent)
            world.simulation.fixedSceneWorlds.push_back(world.scenes.persistent->GetWorldId());
        world.simulation.fixedSceneCursor = 0;
        world.simulation.fixedPhase = RuntimeWorld::FixedPhase::SceneScripts;
        FlushPendingBroadphase();
        if (!current())
            return false;
        const auto phaseStart = ProfileClock::now();
        if (useRuntimeScheduler && world.lifecycle.runtimeLifecycleFixedUpdateCount > 0)
            if (auto callback = m_runtimeLifecycleFixedUpdate)
                callback(world.simulation.admittedFixedDeltaTime);
        if (IsOwnerThreadOrUnset())
            m_lastFrameProfile.fixedUpdateMs += ProfileMsSince(phaseStart);
        if (!current())
            return false;
    }
    if (world.simulation.fixedPhase == RuntimeWorld::FixedPhase::SceneScripts) {
        if (!RuntimeResultsReady(RuntimeFrameBarrier::FixedScript) || !current())
            return false;
        const auto phaseStart = ProfileClock::now();
        while (world.simulation.fixedSceneCursor < world.simulation.fixedSceneWorlds.size()) {
            if (!CanContinueRuntimeFrame())
                return false;
            if (auto *scene = GetSceneByWorldId(world.simulation.fixedSceneWorlds[world.simulation.fixedSceneCursor]))
                scene->FixedUpdate(world.simulation.admittedFixedDeltaTime);
            if (!current() || !CanContinueRuntimeFrame())
                return false;
            ++world.simulation.fixedSceneCursor;
        }
        if (!TransformECSStore::Instance().IsFrameCacheActive())
            FlushPersistentPromotions();
        if (IsOwnerThreadOrUnset())
            m_lastFrameProfile.fixedUpdateMs += ProfileMsSince(phaseStart);
        world.simulation.fixedPhase = RuntimeWorld::FixedPhase::Control;
        EmitRuntimeFrameBarrier(RuntimeFrameBarrier::TransformToPhysics);
        if (!current())
            return false;
    }
    if (world.simulation.fixedPhase == RuntimeWorld::FixedPhase::Control) {
        if (!RuntimeResultsReady(RuntimeFrameBarrier::PhysicsSimulation) || !current())
            return false;
        // Applying a result may author Transform, body, or joint data. The
        // admitted dt belongs to this step even when settings changed while waiting.
        FlushPendingBroadphase();
        SyncCollidersToPhysics(world.simulation.admittedFixedDeltaTime);
        FindOrCreateFixedStepTiming(world, world.simulation.fixedStepIndex)->fixedUpdateEndNs =
            GameFrameClockNanoseconds();
        world.simulation.fixedPhase = RuntimeWorld::FixedPhase::Integration;
        EmitRuntimeFrameBarrier(RuntimeFrameBarrier::PhysicsSimulation);
        if (!current())
            return false;
    }
    if (world.simulation.fixedPhase == RuntimeWorld::FixedPhase::Integration) {
        const uint64_t initialStepIndex = world.simulation.fixedStepIndex;
        const auto accountFixed = [&](uint32_t completedTicks, bool failed) {
            auto &simulation = world.simulation;
            const auto dt = simulation.admittedFixedDeltaTime;
            const auto extraAttempts = failed ? completedTicks : completedTicks - 1;
            if (completedTicks)
                simulation.completedFixedStepIndex = simulation.fixedStepIndex + completedTicks - 1;
            for (uint32_t tick = 0; tick < extraAttempts; ++tick) {
                simulation.fixedTime += static_cast<double>(dt);
                simulation.fixedUnscaledTime += simulation.admittedFixedUnscaledDeltaTime;
            }
            simulation.fixedStepIndex += extraAttempts;
            simulation.fixedTimeAccumulator -= double(dt) * completedTicks;
            if (world.inputTimeline && world.inputTimeline->automaticFrame)
                world.inputTimeline->fixedTime += double(dt) * completedTicks;
            if (IsOwnerThreadOrUnset())
                m_lastFrameProfile.fixedSteps += completedTicks;
        };
        auto &physics = PhysicsWorld::Instance();
        const bool pending = physics.HasPendingStep();
        uint32_t completedTicks = 1;
        if (pending || physics.HasPendingControl() || PhysicsECSStore::Instance().GetAliveRigidbodyCount(world) > 0 ||
            physics.HasActiveParticipants()) {
            world.simulation.fixedHasPhysics = true;
            const auto phaseStart = ProfileClock::now();
            PhysicsStepProfile profile;
            bool completed = false;
            try {
                const auto ticks = pending ? 1u : ResidentFixedTickLimit(world);
                completed = physics.Step(world.simulation.admittedFixedDeltaTime, &profile, ticks);
            } catch (...) {
                // The solver may have changed its retained storage. Preserve the
                // last published world and never replay this admitted step.
                accountFixed(world.physics->completedFixedTicks, true);
                world.simulation.fixedPhase = RuntimeWorld::FixedPhase::Failed;
                world.simulation.pausedStepPending = false;
                Pause();
                throw;
            }
            if (IsOwnerThreadOrUnset()) {
                m_lastFrameProfile.physicsStepMs += ProfileMsSince(phaseStart);
                m_lastFrameProfile.physicsPrepareMs += profile.prepareNs * 1e-6;
                m_lastFrameProfile.physicsCCDMs += profile.ccdNs * 1e-6;
                m_lastFrameProfile.physicsJoltMs += profile.joltNs * 1e-6;
                m_lastFrameProfile.physicsFinishMs += profile.finishNs * 1e-6;
            }
            if (!completed)
                return false;
            completedTicks = world.physics->completedFixedTicks;
        }
        accountFixed(completedTicks, false);
        if (auto *stepTiming = FindOrCreateFixedStepTiming(world, initialStepIndex)) {
            stepTiming->stepIndex = world.simulation.completedFixedStepIndex;
            stepTiming->batchedTicks = completedTicks;
            if (world.simulation.fixedHasPhysics) {
                stepTiming->physicsSubmitNs = world.physics->lastStepSubmitNs;
                stepTiming->physicsCompleteNs = world.physics->lastStepCompleteNs;
                stepTiming->physicsDeviceNs = world.physics->lastStepDeviceNs;
                stepTiming->physicsInitialization = world.physics->lastStepInitialization;
                stepTiming->physicsSubmission = world.physics->lastStepSubmission;
            } else {
                const uint64_t nowNs = GameFrameClockNanoseconds();
                stepTiming->physicsSubmitNs = nowNs;
                stepTiming->physicsCompleteNs = nowNs;
                stepTiming->physicsDeviceNs = 0;
            }
        }
        if (world.simulation.fixedHasPhysics)
            world.physics->stepIndex = world.simulation.fixedStepIndex;
        // Mark before user collision callbacks: a Pause or delayed publication
        // must never repeat the solver or dispatch this batch a second time.
        world.simulation.fixedPhase = RuntimeWorld::FixedPhase::Publication;
        if (!validWorld())
            return false;
    }
    if (world.simulation.fixedPhase == RuntimeWorld::FixedPhase::Publication) {
        // The completed contact batch owns a receiver cursor advanced before
        // user code. Pause resumes here; integration and delivered receivers
        // are not replayed. Stop/epoch changes invalidate the retained batch.
        if (world.simulation.fixedHasPhysics) {
            const auto phaseStart = ProfileClock::now();
            const double events = static_cast<double>(PhysicsWorld::Instance().DispatchContactEvents());
            if (IsOwnerThreadOrUnset()) {
                m_lastFrameProfile.contactEvents += events;
                m_lastFrameProfile.physicsEventsMs += ProfileMsSince(phaseStart);
            }
        }
        if (!current() || !validWorld())
            return false;
        if (!RuntimeResultsReady(RuntimeFrameBarrier::PhysicsToTransform) || !validWorld())
            return false;
        if (world.simulation.fixedHasPhysics) {
            const auto phaseStart = ProfileClock::now();
            // The world published one completed GPU generation. Invalidating
            // consumers here does not read every body back into Transform.
            PublishPhysicsStateToRenderer();
            PhysicsWorld::Instance().PublishFixedTopologyEdits(*world.physics);
            if (IsOwnerThreadOrUnset())
                m_lastFrameProfile.syncRigidbodiesMs += ProfileMsSince(phaseStart);
        }
        world.simulation.publishedFixedStepIndex = world.simulation.completedFixedStepIndex;
        FindOrCreateFixedStepTiming(world, world.simulation.publishedFixedStepIndex)->publishedNs =
            GameFrameClockNanoseconds();
        world.simulation.fixedPhase = RuntimeWorld::FixedPhase::PostNotification;
        if (!current())
            return false;
    }
    if (world.simulation.fixedPhase == RuntimeWorld::FixedPhase::PostNotification) {
        world.simulation.fixedPhase = RuntimeWorld::FixedPhase::PostStep;
        EmitRuntimeFrameBarrier(RuntimeFrameBarrier::PhysicsToTransform);
        if (!current())
            return false;
    }
    if (!RuntimeResultsReady(RuntimeFrameBarrier::PhysicsPostScript) || !current())
        return false;
    if (auto failure = std::exchange(world.physics->deferredFixedFailure, {})) {
        PhysicsWorld::Instance().FailStep(*world.physics);
        world.simulation.fixedPhase = RuntimeWorld::FixedPhase::Failed;
        world.simulation.pausedStepPending = false;
        Pause();
        std::rethrow_exception(failure);
    }
    world.simulation.fixedPhase = RuntimeWorld::FixedPhase::Idle;
    return true;
}

void SceneManager::FlushPendingBroadphase()
{
    auto &world = CurrentWorld();
    if (IsOwnerThreadOrUnset())
        MeshCollider::FlushCompletedCooking();
    auto &store = PhysicsECSStore::Instance();
    auto &pw = PhysicsWorld::Instance();
    if (!pw.IsInitialized())
        return;

    // Bind deferred actors before removing and adding broadphase membership.
    auto pendingBodies = store.ConsumePendingBodyCreations(world);
    if (pendingBodies.empty() && !store.HasPendingBroadphaseAdds(world) && !store.HasPendingBroadphaseRemoves(world)) {
        store.DrainPendingJoints(world);
        return;
    }

    for (auto handle : pendingBodies) {
        if (store.IsValid(handle) &&
            (store.GetActor(handle).bodyId == UINT32_MAX || pw.NeedsBodyBindingChange(store.GetActor(handle))))
            store.RegisterActor(handle);
    }

    // ── Remove before add ──
    // Gameplay callbacks may toggle Collider.enabled. Keep those removals
    // before additions in the owning backend's ordered author prefix.
    for (const uint32_t bodyId : store.ConsumePendingBroadphaseRemoves(world)) {
        pw.RemoveBodyFromBroadphase(bodyId);
    }

    // Publish additions through the same ordered GPU author command source.
    auto pending = store.ConsumePendingBroadphaseAdds(world);
    if (pending.empty()) {
        store.DrainPendingJoints(world);
        return;
    }

    pw.AddBodiesBatch(pending);
    // Both endpoints' actor initialization and residency now precede the
    // Joint topology group in the same ordered author command source.
    store.DrainPendingJoints(world);
}

void SceneManager::SyncDraggedTransforms(float motionDeltaTime, bool requestPresentation)
{
    FlushPendingBroadphase();
    SyncCollidersToPhysics(CurrentWorld().simulation.isPaused ? 0.0f : motionDeltaTime);
    if (requestPresentation)
        RequestPausedAuthorPresentation();
}

void SceneManager::SyncTransforms()
{
    // First pass starts any deferred mesh cooking. Explicit SyncTransforms is
    // a barrier: wait for those immutable CPU jobs, commit them on this main
    // thread, then create/rebuild bodies before returning.
    FlushPendingBroadphase();
    PhysicsECSStore::Instance().MarkAllCollidersDirty(CurrentWorld());
    SyncCollidersToPhysics(0.0f);
    // Scale changes discovered above can start mesh cooking too. Include
    // those jobs in this explicit barrier rather than waiting before discovery.
    MeshCollider::FlushCompletedCooking(true);
    FlushPendingBroadphase();
    SyncCollidersToPhysics(0.0f);
    PhysicsWorld::Instance().PrepareRaycastBatchQuery();
}

void SceneManager::ForceAllBodiesToCurrentTransform()
{
    TransformECSStore::PhysicsPoseReadScope authored(TransformECSStore::Instance());
    auto &pw = PhysicsWorld::Instance();
    if (!pw.IsInitialized())
        return;

    PhysicsECSStore::Instance().ForEachAliveCollider([&pw](ColliderECSData &data) {
        auto *col = data.owner;
        if (!col || col->GetBodyId() == 0xFFFFFFFF)
            return;

        auto *go = col->GetGameObject();
        if (!go)
            return;

        Transform *tf = go->GetTransform();
        if (!tf)
            return;

        glm::quat rot = tf->GetWorldRotation();
        glm::vec3 pos = tf->GetPosition();
        pw.SetBodyPosition(col->GetBodyId(), pos, rot);
    });
}

WorldSnapshot SceneManager::SaveWorldSnapshot(uint64_t worldId)
{
    if (!IsOwnerThreadOrUnset())
        throw std::logic_error("World snapshots require the engine owner thread");
    RuntimeWorld *world = worldId == 0 ? &CurrentWorld() : FindRuntimeWorld(worldId);
    if (!world)
        throw std::invalid_argument("SaveWorldSnapshot: world not found");
    return WorldSnapshot::Capture(*world);
}

void SceneManager::RestoreWorldSnapshot(uint64_t worldId, const WorldSnapshot &snapshot)
{
    if (!IsOwnerThreadOrUnset())
        throw std::logic_error("World snapshots require the engine owner thread");
    RuntimeWorld *world = worldId == 0 ? &CurrentWorld() : FindRuntimeWorld(worldId);
    if (!world)
        throw std::invalid_argument("RestoreWorldSnapshot: world not found");
    WorldSnapshot::Restore(*world, snapshot);
}

size_t SceneManager::ResetWorldsMasked(const std::vector<uint64_t> &worldIds, const std::vector<uint8_t> &mask,
                                       const std::vector<const WorldSnapshot *> &snapshots)
{
    if (!IsOwnerThreadOrUnset())
        throw std::logic_error("World snapshot restore requires the engine owner thread");
    if (worldIds.size() != mask.size())
        throw std::invalid_argument("ResetWorldsMasked: worldIds and mask lengths must match");
    if (snapshots.size() != 1 && snapshots.size() != worldIds.size())
        throw std::invalid_argument("ResetWorldsMasked: snapshots must have length 1 or match worldIds");

    struct SelectedEntry
    {
        RuntimeWorld *world = nullptr;
        const WorldSnapshot *snapshot = nullptr;
        uint32_t maskIndex = 0;
        std::shared_ptr<const physics::inxphygpu::InxPhyGpuFixedPublication> gpuPublication;
    };
    std::vector<SelectedEntry> selected;
    selected.reserve(worldIds.size());
    for (size_t i = 0; i < worldIds.size(); ++i) {
        if (!mask[i])
            continue;
        RuntimeWorld *w = FindRuntimeWorld(worldIds[i]);
        const WorldSnapshot *snap = snapshots.size() == 1 ? snapshots[0] : snapshots[i];
        if (!w || !snap)
            throw std::invalid_argument("ResetWorldsMasked: invalid world or null snapshot");
        WorldSnapshot::ValidateRestore(*w, *snap);
        selected.push_back({w, snap, static_cast<uint32_t>(i), nullptr});
    }
    if (selected.empty())
        return 0;

    // Batch GPU world restores per shared InxPhyGpuSceneRuntime into one VRAM->VRAM submission.
    using GpuRuntime = physics::inxphygpu::InxPhyGpuSceneRuntime;
    std::unordered_map<GpuRuntime *, std::vector<size_t>> gpuGroups;
    std::vector<size_t> cpuIndices;
    for (size_t idx = 0; idx < selected.size(); ++idx) {
        auto *w = selected[idx].world;
        if (w->physics->UsesGpu())
            gpuGroups[w->physics->nativeRuntime.get()].push_back(idx);
        else
            cpuIndices.push_back(idx);
    }
    for (auto &[runtime, groupIndices] : gpuGroups) {
        std::vector<GpuRuntime::WorldSnapshotRestoreItem> items;
        items.reserve(groupIndices.size());
        for (size_t idx : groupIndices) {
            const auto &entry = selected[idx];
            items.push_back({entry.world->id, entry.maskIndex, &entry.snapshot->gpuState});
        }
        auto pub = runtime->RestoreWorldSnapshotsBatch(items);
        for (size_t idx : groupIndices)
            selected[idx].gpuPublication = pub;
    }

    if (cpuIndices.size() > 1 && JobSystem::IsAvailable()) {
        std::vector<std::exception_ptr> cpuErrors(cpuIndices.size());
        JobSystem::Get().ParallelFor(
            static_cast<uint32_t>(cpuIndices.size()),
            [&](uint32_t i) {
                const auto &entry = selected[cpuIndices[i]];
                try {
                    WorldSnapshot::RestoreValidated(*entry.world, *entry.snapshot, nullptr, false);
                } catch (...) {
                    cpuErrors[i] = std::current_exception();
                }
            },
            JobDomain::Physics, JobPriority::Critical);
        for (auto &err : cpuErrors)
            if (err)
                std::rethrow_exception(err);
    } else {
        for (size_t idx : cpuIndices) {
            const auto &entry = selected[idx];
            WorldSnapshot::RestoreValidated(*entry.world, *entry.snapshot, nullptr, false);
        }
    }

    for (const auto &[runtime, groupIndices] : gpuGroups) {
        (void)runtime;
        for (size_t idx : groupIndices) {
            const auto &entry = selected[idx];
            WorldSnapshot::RestoreValidated(*entry.world, *entry.snapshot, entry.gpuPublication, false);
        }
    }

    for (const auto &entry : selected) {
        const WorldExecutionScope scope(entry.world);
        PublishPhysicsTransformsToRenderer();
    }
    return selected.size();
}

size_t SceneManager::ResetWorldsGpuPhysicsMasked(const std::vector<uint64_t> &worldIds,
                                                 const std::shared_ptr<rhi::ComputeBuffer> &maskBuffer,
                                                 uint64_t maskByteOffset, uint32_t maskMode,
                                                 const std::vector<const WorldSnapshot *> &snapshots)
{
    if (!IsOwnerThreadOrUnset())
        throw std::logic_error("World snapshot restore requires the engine owner thread");
    if (worldIds.empty())
        return 0;
    if (!maskBuffer)
        throw std::invalid_argument("ResetWorldsGpuPhysicsMasked requires a non-null GPU mask buffer");
    if (snapshots.size() != 1 && snapshots.size() != worldIds.size())
        throw std::invalid_argument("ResetWorldsGpuPhysicsMasked: snapshots must have length 1 or match worldIds");

    using GpuRuntime = physics::inxphygpu::InxPhyGpuSceneRuntime;
    struct ParticipantRestore
    {
        std::shared_ptr<PhysicsParticipant> owner;
        PhysicsParticipant::MaskedRestorePreparation prepared;
    };
    struct Candidate
    {
        RuntimeWorld *world = nullptr;
        const WorldSnapshot *snapshot = nullptr;
        uint32_t maskIndex = 0;
        std::vector<ParticipantRestore> participants;
    };
    std::unordered_map<GpuRuntime *, std::vector<Candidate>> groups;
    std::unordered_set<uint64_t> seenIds;
    seenIds.reserve(worldIds.size());
    for (size_t i = 0; i < worldIds.size(); ++i) {
        if (!seenIds.insert(worldIds[i]).second)
            throw std::invalid_argument("ResetWorldsGpuPhysicsMasked: duplicate world id in batch");
        RuntimeWorld *w = FindRuntimeWorld(worldIds[i]);
        const WorldSnapshot *snap = snapshots.size() == 1 ? snapshots[0] : snapshots[i];
        if (!w || (w->handle && w->handle->destroyRequested) || !snap)
            throw std::invalid_argument("ResetWorldsGpuPhysicsMasked: invalid world or snapshot");
        if (!w->physics->UsesGpu())
            throw std::invalid_argument("ResetWorldsGpuPhysicsMasked requires GPU physics worlds");
        const WorldExecutionScope participantScope(w);
        WorldSnapshot::ValidateRestore(*w, *snap);
        Candidate candidate{w, snap, static_cast<uint32_t>(i), {}};
        size_t participantIndex = 0;
        for (const auto &weak : w->physics->participants)
            if (auto owner = weak.lock(); owner && !owner->IsRetired()) {
                auto prepared = owner->PrepareMaskedRestoreCheckpoint(snap->participantStates.at(participantIndex++));
                candidate.participants.push_back({std::move(owner), std::move(prepared)});
            }
        groups[w->physics->nativeRuntime.get()].push_back(std::move(candidate));
    }
    // Fix observations at the preceding complete boundary before any selected
    // state can be overwritten. RW bindings below retain their frozen storage
    // through the shared RHI copy-on-write path.
    for (const auto &[runtime, candidates] : groups)
        for (const auto &candidate : candidates) {
            const WorldExecutionScope participantScope(candidate.world);
            PhysicsWorld::Instance().FreezeParticipantOutputs(*candidate.world->physics);
        }
    for (auto &[runtime, candidates] : groups) {
        std::vector<GpuRuntime::WorldSnapshotRestoreItem> items;
        items.reserve(candidates.size());
        for (const auto &cand : candidates) {
            items.push_back({cand.world->id, cand.maskIndex, &cand.snapshot->gpuState});
            auto &item = items.back();
            for (const auto &participant : cand.participants) {
                item.participantRanges.insert(item.participantRanges.end(), participant.prepared.ranges.begin(),
                                              participant.prepared.ranges.end());
                item.participantUploads.insert(item.participantUploads.end(), participant.prepared.uploads.begin(),
                                               participant.prepared.uploads.end());
            }
        }
        auto pub = runtime->RestoreWorldSnapshotsDeviceMask(maskBuffer, maskByteOffset, maskMode, items);
        for (const auto &cand : candidates) {
            for (const auto &participant : cand.participants)
                participant.owner->AcceptMaskedRestoreCheckpoint(participant.prepared);
            auto &domain = *cand.world->physics;
            domain.nativeFixedPublication = pub;
            domain.restoredJointPublication = pub->HasRestoredJointState() ? pub : nullptr;
            domain.requestedMotion.clear();
            domain.cachedJointMotion.clear();
            domain.presentationPoseReads.reset();
            domain.queryGeneration.fetch_add(1, std::memory_order_release);
            domain.rendering.ready.reset();
            domain.rendering.pendingAsync.reset();
            domain.rendering.acceptedKeys.reset();
            domain.RequestInxPhyGpuAuthorPresentation();
        }
    }
    return worldIds.size();
}

size_t SceneManager::StepWorldsParallel(const std::vector<uint64_t> &worldIds, float deltaTime, bool runFixedUpdate)
{
    if (!IsOwnerThreadOrUnset())
        throw std::logic_error("StepWorldsParallel requires the engine owner thread");
    if (!std::isfinite(deltaTime) || deltaTime <= 0.0f)
        throw std::invalid_argument("StepWorldsParallel: deltaTime must be positive and finite");
    if (worldIds.empty())
        return 0;

    std::vector<RuntimeWorld *> worlds;
    worlds.reserve(worldIds.size());
    std::unordered_set<uint64_t> seenIds;
    seenIds.reserve(worldIds.size());
    for (uint64_t id : worldIds) {
        if (!seenIds.insert(id).second)
            throw std::invalid_argument("StepWorldsParallel: duplicate world id in batch");
        RuntimeWorld *w = FindRuntimeWorld(id);
        if (!w || (w->handle && w->handle->destroyRequested))
            throw std::invalid_argument("StepWorldsParallel: world not found or retiring");
        if (!w->simulation.isPlaying)
            throw std::logic_error("StepWorldsParallel requires active Play worlds");
        if (w->simulation.fixedPhase == RuntimeWorld::FixedPhase::Failed)
            throw std::runtime_error("StepWorldsParallel: physical step previously failed on target world");
        if (w->frame.phase != RuntimeWorld::FramePhase::Idle || w->simulation.fixedExecuting ||
            w->physics->retainingSceneTopology || w->simulation.fixedPhase != RuntimeWorld::FixedPhase::Idle ||
            w->physics->stepPending)
            throw std::logic_error("StepWorldsParallel requires worlds at an idle frame boundary");
        worlds.push_back(w);
    }

    // Callbacks can retire other members while this batch still holds their
    // native owners. The execution scope also prevents reentrant Fixed admission.
    struct FixedBatchScope
    {
        const std::vector<RuntimeWorld *> &worlds;
        explicit FixedBatchScope(const std::vector<RuntimeWorld *> &selected) : worlds(selected)
        {
            for (auto *world : worlds) {
                ++world->executionScopes;
                world->simulation.fixedExecuting = true;
            }
        }
        ~FixedBatchScope()
        {
            for (auto *world : worlds) {
                world->simulation.fixedExecuting = false;
                --world->executionScopes;
            }
        }
    } batchScope(worlds);
    const auto live = [](const RuntimeWorld &world) {
        return world.simulation.isPlaying && !world.handle->destroyRequested && !world.physics->retiring;
    };
    if (!runFixedUpdate && worlds.size() > 1 && JobSystem::IsAvailable()) {
        JobSystem::Get().ParallelFor(
            static_cast<uint32_t>(worlds.size()),
            [&](uint32_t index) {
                RuntimeWorld *w = worlds[index];
                if (!live(*w))
                    return;
                auto &tfStore = *w->stores.transforms;
                for (const auto &scene : w->scenes.loaded)
                    if (scene)
                        tfStore.SyncSceneWorldMatrices(scene.get());
                if (w->scenes.persistent)
                    tfStore.SyncSceneWorldMatrices(w->scenes.persistent.get());
            },
            JobDomain::Runtime, JobPriority::Critical);
    }
    auto &physics = PhysicsWorld::Instance();
    std::vector<PhysicsDomain *> physicsDomains;
    physicsDomains.reserve(worlds.size());

    for (RuntimeWorld *world : worlds) {
        if (!live(*world))
            continue;
        const WorldExecutionScope worldScope(world);
        const bool wasStepping = world->simulation.isStepping;
        if (world->simulation.isPaused)
            world->simulation.isStepping = true;
        struct SteppingRestore
        {
            RuntimeWorld &target;
            bool previous;
            ~SteppingRestore()
            {
                target.simulation.isStepping = previous;
            }
        } steppingRestore{*world, wasStepping};

        auto &sim = world->simulation;
        const auto epoch = sim.simulationEpoch;
        const auto current = [&] { return live(*world) && sim.simulationEpoch == epoch; };
        sim.admittedFixedDeltaTime = deltaTime;
        sim.admittedFixedUnscaledDeltaTime =
            sim.timeScale > 0.0f ? static_cast<double>(deltaTime / sim.timeScale) : 0.0;
        ++sim.fixedStepIndex;
        const uint64_t admittedNs = GameFrameClockNanoseconds();
        auto *stepTiming = FindOrCreateFixedStepTiming(*world, sim.fixedStepIndex);
        stepTiming->admittedNs = admittedNs;
        stepTiming->fixedUpdateStartNs = admittedNs;
        sim.fixedTime += static_cast<double>(deltaTime);
        sim.fixedUnscaledTime += sim.admittedFixedUnscaledDeltaTime;

        for (const auto &scene : world->scenes.loaded) {
            if (scene)
                scene->ProcessPendingStarts();
            if (!current())
                break;
        }
        if (!current())
            continue;
        if (world->scenes.persistent)
            world->scenes.persistent->ProcessPendingStarts();
        if (!current())
            continue;

        FlushPendingBroadphase();
        if (runFixedUpdate) {
            RuntimeLifecycleScopeEnd lifecycleEnd{*world, m_runtimeLifecycleEnd};
            const bool useScheduler = BeginRuntimeLifecycleFrame();
            if (current() && useScheduler && world->lifecycle.runtimeLifecycleFixedUpdateCount > 0 &&
                m_runtimeLifecycleFixedUpdate)
                m_runtimeLifecycleFixedUpdate(deltaTime);
            if (!current())
                continue;
            std::vector<uint64_t> sceneWorlds;
            for (const auto &scene : world->scenes.loaded)
                if (scene)
                    sceneWorlds.push_back(scene->GetWorldId());
            if (world->scenes.persistent)
                sceneWorlds.push_back(world->scenes.persistent->GetWorldId());
            for (uint64_t sceneId : sceneWorlds) {
                if (auto *scene = GetSceneByWorldId(sceneId))
                    scene->FixedUpdate(deltaTime);
                if (!current())
                    break;
            }
            if (!current())
                continue;
            if (!TransformECSStore::Instance().IsFrameCacheActive())
                FlushPersistentPromotions();
            EmitRuntimeFrameBarrier(RuntimeFrameBarrier::TransformToPhysics);
        }
        if (!current())
            continue;

        FlushPendingBroadphase();
        SyncCollidersToPhysics(deltaTime);
        FindOrCreateFixedStepTiming(*world, sim.fixedStepIndex)->fixedUpdateEndNs = GameFrameClockNanoseconds();

        const bool hasPhysics = physics.HasPendingControl() ||
                                PhysicsECSStore::Instance().GetAliveRigidbodyCount(*world) > 0 ||
                                physics.HasActiveParticipants();
        sim.fixedHasPhysics = hasPhysics;
        if (hasPhysics)
            physicsDomains.push_back(world->physics.get());
    }
    for (auto *domain : physicsDomains)
        if (live(domain->owner))
            domain->owner.simulation.fixedPhase = RuntimeWorld::FixedPhase::Integration;

    size_t published = 0;
    const auto publish = [&](RuntimeWorld &target) {
        if (!live(target))
            return;
        auto *world = &target;
        const WorldExecutionScope worldScope(&target);
        auto &sim = world->simulation;
        const auto epoch = sim.simulationEpoch;
        const auto current = [&] { return live(target) && sim.simulationEpoch == epoch; };
        const uint32_t ticks =
            (sim.fixedHasPhysics && world->physics->completedFixedTicks > 0) ? world->physics->completedFixedTicks : 1u;
        const uint32_t extraTicks = ticks - 1u;
        sim.completedFixedStepIndex = sim.fixedStepIndex + extraTicks;
        for (uint32_t t = 0; t < extraTicks; ++t) {
            sim.fixedTime += static_cast<double>(deltaTime);
            sim.fixedUnscaledTime += sim.admittedFixedUnscaledDeltaTime;
        }
        sim.fixedStepIndex += extraTicks;
        sim.fixedTimeAccumulator = (std::max)(0.0, sim.fixedTimeAccumulator - static_cast<double>(deltaTime) * ticks);
        if (auto *stepTiming = FindOrCreateFixedStepTiming(*world, sim.completedFixedStepIndex)) {
            stepTiming->stepIndex = sim.completedFixedStepIndex;
            stepTiming->batchedTicks = ticks;
            if (sim.fixedHasPhysics) {
                stepTiming->physicsSubmitNs = world->physics->lastStepSubmitNs;
                stepTiming->physicsCompleteNs = world->physics->lastStepCompleteNs;
                stepTiming->physicsDeviceNs = world->physics->lastStepDeviceNs;
                stepTiming->physicsInitialization = world->physics->lastStepInitialization;
                stepTiming->physicsSubmission = world->physics->lastStepSubmission;
            } else {
                const uint64_t nowNs = GameFrameClockNanoseconds();
                stepTiming->physicsSubmitNs = nowNs;
                stepTiming->physicsCompleteNs = nowNs;
                stepTiming->physicsDeviceNs = 0;
            }
        }
        if (sim.fixedHasPhysics) {
            sim.fixedPhase = RuntimeWorld::FixedPhase::Publication;
            world->physics->stepIndex = sim.fixedStepIndex;
            (void)physics.DispatchContactEvents();
            if (!current())
                return;
            PublishPhysicsStateToRenderer();
            if (!current())
                return;
            physics.PublishFixedTopologyEdits(*world->physics);
        }
        sim.publishedFixedStepIndex = sim.completedFixedStepIndex;
        FindOrCreateFixedStepTiming(*world, sim.publishedFixedStepIndex)->publishedNs = GameFrameClockNanoseconds();
        ++published;
        if (runFixedUpdate) {
            sim.fixedPhase = RuntimeWorld::FixedPhase::PostStep;
            EmitRuntimeFrameBarrier(RuntimeFrameBarrier::PhysicsToTransform);
        }
        if (current())
            sim.fixedPhase = RuntimeWorld::FixedPhase::Idle;
    };
    const auto failures = physics.StepDomainsParallel(physicsDomains, deltaTime, publish);
    for (auto *world : worlds)
        if (!world->simulation.fixedHasPhysics)
            publish(*world);

    // Finish unrelated worlds before surfacing the batch's first error.
    std::exception_ptr firstFailure;
    for (const auto &failure : failures) {
        auto &world = failure.domain->owner;
        if (!live(world))
            continue;
        if (!firstFailure)
            firstFailure = failure.error;
        world.simulation.fixedPhase = RuntimeWorld::FixedPhase::Failed;
        try {
            std::rethrow_exception(failure.error);
        } catch (const std::exception &error) {
            ReportFailedPhysicsWorld(world, error.what());
        } catch (...) {
            ReportFailedPhysicsWorld(world, "Unknown error during the physical step");
        }
    }
    if (firstFailure)
        std::rethrow_exception(firstFailure);
    return published;
}
} // namespace infernux
