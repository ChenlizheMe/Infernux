#pragma once

#if !defined(INFERNUX_RUNTIME_MINIMAL_HOST)
#include "EditorCameraController.h"
#endif
#include "RuntimeWorld.h"
#include "Scene.h"
#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <core/math/FrameTimeSmoothing.h>
#include <functional>
#include <memory>
#include <optional>
#include <stdexcept>
#include <string>
#include <tuple>
#include <unordered_map>
#include <unordered_set>
#include <vector>

namespace infernux
{

// Forward declaration for MeshRenderer registry
class MeshRenderer;
class SkinnedMeshRenderer;
class SkeletonInstance;
class FrameWorkOwner;
struct FrameWorkFacts;
// Forward declaration for Light registry
class Light;

/**
 * @brief SceneManager - singleton that manages all scenes.
 *
 * Handles scene loading, switching, and provides access to the active scene.
 * In editor mode, it also manages the editor scene camera.
 */
class SceneManager
{
  public:
    struct FrameProfile
    {
        double editorCameraMs = 0.0;
        double editorUpdateMs = 0.0;
        double pendingStartsMs = 0.0;
        double syncExternalMovesMs = 0.0;
        double syncCollidersMs = 0.0;
        double fixedUpdateMs = 0.0;
        double physicsStepMs = 0.0;
        double physicsPrepareMs = 0.0;
        double physicsCCDMs = 0.0;
        double physicsJoltMs = 0.0;
        double physicsFinishMs = 0.0;
        double physicsEventsMs = 0.0;
        double syncRigidbodiesMs = 0.0;
        double interpolationMs = 0.0;
        double gameplayUpdateMs = 0.0;
        double lateUpdateMs = 0.0;
        double audioMs = 0.0;
        double endFrameMs = 0.0;
        double fixedSteps = 0.0;
        double colliderSyncCandidates = 0.0;
        double rigidbodySyncCandidates = 0.0;
        double interpolationCandidates = 0.0;
        double contactEvents = 0.0;
    };

    // Singleton access
    static SceneManager &Instance();

    [[nodiscard]] RuntimeWorld &CurrentWorld() noexcept;
    [[nodiscard]] const RuntimeWorld &CurrentWorld() const noexcept;
    [[nodiscard]] const RuntimeWorld *QueryWorld() const noexcept;
    [[nodiscard]] uint64_t GetCurrentRuntimeWorldId() const noexcept;

    /// Authoring and runtime ownership stay distinct; Scene identities never move between them.
    [[nodiscard]] RuntimeWorld &AuthoringWorld() noexcept
    {
        return *m_authoringWorld;
    }
    [[nodiscard]] const RuntimeWorld &AuthoringWorld() const noexcept
    {
        return *m_authoringWorld;
    }
    [[nodiscard]] RuntimeWorld *FindRuntimeWorld(uint64_t id) const noexcept;
    [[nodiscard]] RuntimeWorld *GetPrimaryRuntimeWorld() const noexcept;
    [[nodiscard]] std::vector<uint64_t> GetRuntimeWorldIds() const;
    [[nodiscard]] std::vector<std::shared_ptr<RuntimeWorldHandle>> GetPublishedRuntimeWorldHandles() const;
    [[nodiscard]] bool IsPreparingRuntimeWorld(const RuntimeWorld &world) const noexcept;

    /// Internal scene-transaction entry points, not the public multi-world API.
    RuntimeWorld &BeginRuntimeWorld();
    std::shared_ptr<RuntimeWorldHandle> ReserveRuntimeWorld();
    RuntimeWorld &BeginReservedRuntimeWorld(const std::shared_ptr<RuntimeWorldHandle> &handle);
    std::shared_ptr<RuntimeWorldHandle> GetRuntimeWorldHandle(uint64_t id) const;
    std::vector<std::shared_ptr<RuntimeWorldHandle>> GetManagedRuntimeWorldHandles() const;
    void CancelReservedRuntimeWorld(const std::shared_ptr<RuntimeWorldHandle> &handle, const std::string &state,
                                    const std::string &reason);
    void RequestRuntimeWorldPrimary(const std::shared_ptr<RuntimeWorldHandle> &handle);
    Scene *CreatePreparingPersistentScene();
    uint64_t BeginRuntimeWorldManagementSession();
    void EndRuntimeWorldManagementSession();
    [[nodiscard]] bool IsRuntimeWorldManagementActive() const noexcept
    {
        return m_activeManagementSession != 0;
    }
    bool PublishRuntimeWorld(uint64_t id);
    void RemapPreparingWorldReferences(uint64_t id, const std::unordered_map<uint64_t, uint64_t> &components);
    void BeginRuntimeWorldRetirement(uint64_t id);
    bool RetireRuntimeWorldScenes(uint64_t id);
    bool FinishRuntimeWorldRetirement(uint64_t id);
    bool CollectRetiredRuntimeWorlds();
    void CompleteShutdown();
    void EnsureAuthoringWorld();
    void SetPrimaryRuntimeWorld(uint64_t id);
    void SetRuntimeWorldRetirementCallbacks(std::function<void(uint64_t)> begin, std::function<void(uint64_t)> finish);

    // Prevent copying
    SceneManager(const SceneManager &) = delete;
    SceneManager &operator=(const SceneManager &) = delete;

    // ========================================================================
    // Scene management
    // ========================================================================

    /// @brief Create a new empty scene
    Scene *CreateScene(const std::string &name);

    /// Editor-owned content excluded from scene enumeration, rendering and physics.
    Scene *CreatePreviewScene(const std::string &name);
    void ClosePreviewScene(Scene *scene);
    [[nodiscard]] const std::vector<std::unique_ptr<Scene>> &GetPreviewScenes() const noexcept
    {
        return m_previewScenes;
    }

    /// @brief Set the active scene
    void SetActiveScene(Scene *scene);

    /// @brief Get the currently active scene
    [[nodiscard]] Scene *GetActiveScene() const
    {
        const auto *world = QueryWorld();
        return world ? world->scenes.active : nullptr;
    }

    /// Publish an explicit time jump in the active world. This is intentionally
    /// separate from Pause/Resume and ordinary simulation updates.
    void MarkActiveSceneTemporalDiscontinuity() noexcept
    {
        if (CurrentWorld().scenes.active)
            CurrentWorld().scenes.active->MarkTemporalDiscontinuity();
    }

    /// @brief Unload a scene
    void UnloadScene(Scene *scene);

    /// @brief Unload all scenes
    void UnloadAllScenes();

    /// Reorder a loaded Scene relative to another loaded Scene.
    /// This changes the single authoritative loaded-scene order used by the
    /// Hierarchy, rendering, lifecycle dispatch, serialization and public
    /// scene enumeration. Scene identities and the active Scene are preserved.
    bool MoveSceneAdjacent(uint64_t draggedWorldId, uint64_t targetWorldId, bool after);

    /// @brief Full engine-shutdown teardown.
    ///
    /// Destroys every scene, persistent (DontDestroyOnLoad) object, and the
    /// editor camera while the physics world and ECS stores are still alive.
    /// Must be called from Infernux::Cleanup() BEFORE PhysicsWorld::Shutdown();
    /// the SceneManager singleton itself is intentionally leaked so no scene
    /// teardown ever happens during C++ static destruction.
    void Shutdown();

    /// @brief Get a scene by name
    [[nodiscard]] Scene *GetScene(const std::string &name) const;
    [[nodiscard]] Scene *GetSceneByWorldId(uint64_t worldId) const noexcept;
    [[nodiscard]] Scene *GetSceneAt(size_t index) const
    {
        const auto *world = QueryWorld();
        return world && index < world->scenes.loaded.size() ? world->scenes.loaded[index].get() : nullptr;
    }

    /// @brief Get all loaded scenes
    [[nodiscard]] const std::vector<std::unique_ptr<Scene>> &GetAllScenes() const
    {
        static const std::vector<std::unique_ptr<Scene>> empty;
        const auto *world = QueryWorld();
        return world ? world->scenes.loaded : empty;
    }

    [[nodiscard]] size_t GetSceneCount() const
    {
        const auto *world = QueryWorld();
        return world ? world->scenes.loaded.size() : 0;
    }

    // ========================================================================
    // Frame update
    // ========================================================================

    /// @brief Call at the start of the game (after first scene loads)
    void Start();

    /// @brief Call every frame
    void Update(float deltaTime);

    /// Collect Host time and input, then service ready logical phases within the existing allowance.
    void ServiceRuntimeFrames(FrameWorkOwner &work, float hostDeltaTime, bool explicitDelta = false,
                              GameFramePacing pacing = {}, bool hasRenderOpportunity = false);
    /// Close the render decision for published automatic frames, including skipped views.
    void FinishRuntimeRenderOpportunity(const std::function<bool(const RuntimeWorld &)> &acceptsNextFrame = {});
    [[nodiscard]] bool IsRuntimeFramePaced() const noexcept { return m_runtimeFramePeriod > 0; }
    void ContinueRuntimeFrames(FrameWorkOwner &work, std::chrono::steady_clock::time_point pacingDeadline,
                               bool graphicsOpportunityUnused);
    [[nodiscard]] bool HasPendingRuntimeContinuation() const noexcept
    {
        return m_runtimeContinuationNanoseconds != 0;
    }
    /// Earliest fixed interval among running Worlds with already admitted work.
    /// Event-driven hosts can service it between presentation opportunities.
    [[nodiscard]] std::optional<float> PendingRuntimeServiceInterval() const noexcept;
    void BindRuntimeFrameWork(FrameWorkOwner &work);
    void SetRuntimeFramePublicationCallbacks(std::function<bool(RuntimeWorld &)> publish,
                                             std::function<void(uint64_t)> retire,
                                             std::function<bool(RuntimeWorld &)> pausedAuthor = {});
    [[nodiscard]] bool CanContinueRuntimeFrame() const noexcept;
    void ReportRuntimeFrameProgress() noexcept;
    void SetRuntimeInputCallback(std::function<void()> callback);
    void FinishStepPresentation(bool completeStep);
    void FinishReadyStepPresentations();
    void SetRuntimeFramePresentationCallback(std::function<bool(RuntimeWorld &)> callback)
    {
        m_runtimeFramePresentation = std::move(callback);
    }

    /// Flush deferred body creation and dirty static Collider poses before a
    /// scene query. Static-only scenes otherwise defer this work because they
    /// have no dynamics or contacts to simulate.
    void EnsurePhysicsQueriesCurrent();

    /// @brief Call every frame after Update
    void LateUpdate(float deltaTime);
    [[nodiscard]] float GetFrameDeltaTime() const
    {
        return CurrentWorld().simulation.frameTime.deltaTime;
    }
    [[nodiscard]] const RuntimeWorld::FrameTime &GetFrameTime() const noexcept
    {
        return CurrentWorld().simulation.frameTime;
    }
    void StartRuntimeClock();
    [[nodiscard]] double GetRealtimeSinceStartup() const noexcept
    {
        return std::chrono::duration<double>(std::chrono::steady_clock::now() - m_startupTime).count();
    }

    /// @brief Process pending destroys at end of frame
    void EndFrame(bool completeStep = true);

    /// @brief Manually flush Transform changes to the physics engine.
    /// Unity equivalent: Physics.SyncTransforms().
    /// Useful when script code modifies transforms in Update and needs
    /// immediate physics queries (raycast, overlap) against the new positions.
    /// Normally called automatically before each physics step; calling it
    /// explicitly is only needed for same-frame queries after transform edits.
    void SyncTransforms();
    /// Queue dirty editor targets; positive dt drives contact velocity in Play.
    void SyncDraggedTransforms(float motionDeltaTime, bool requestPresentation = true);
    void RequestPausedAuthorPresentation();
    void NotifyAuthorPresentationChanged(GameObject *owner = nullptr);
    void BeginPresentationAssetObservation();
    void ObservePresentationAsset(const std::string &guid);

    /// Publish the Transform writes collected during the current frame to
    /// physics. Called once after TransformECSStore::EndFrameCache().
    void PublishAuthoredTransformsToPhysics();

    /// Invalidate render-view caches after a batch of physics-owned Transform
    /// poses is committed. This intentionally does not dirty colliders.
    void PublishPhysicsTransformsToRenderer() noexcept;

    /// Publish a completed physical generation to ordinary meshes and bone
    /// palettes at the same consumer boundary, without sampling every body.
    void PublishPhysicsStateToRenderer();

    [[nodiscard]] const FrameProfile &GetLastFrameProfile() const
    {
        return m_lastFrameProfile;
    }

    /// Unadmitted input/time records. One automatic record may hold multiple fixed steps.
    [[nodiscard]] size_t GetPendingRuntimeFrameCount() const noexcept
    {
        size_t count = 0;
        if (const auto *world = QueryWorld())
            for (const auto &record : world->frame.pending)
                count += record.explicitFrames;
        return count;
    }
    [[nodiscard]] double GetQueuedSimulationSeconds() const noexcept;

    /// Completed logical gameplay frames for the current active runtime scene.
    /// Advances after Update, LateUpdate, required consumers and complete
    /// publication succeed; Host-only and pending opportunities do not count.
    [[nodiscard]] uint64_t GetRuntimeFrameCount() const noexcept
    {
        return CurrentWorld().simulation.runtimeFrameCount;
    }

    /// Simulation session identity; changes only at Fresh Play and Stop.
    [[nodiscard]] uint64_t GetSimulationEpoch() const noexcept
    {
        return CurrentWorld().simulation.simulationEpoch;
    }
    using SimulationState = std::tuple<uint64_t, bool, bool, uint64_t, bool>;
    [[nodiscard]] SimulationState GetSimulationState() const noexcept;
    /// Fixed bundles begun in this session, including empty-body and paused steps.
    [[nodiscard]] uint64_t GetFixedStepIndex() const noexcept
    {
        return CurrentWorld().simulation.fixedStepIndex;
    }
    /// Last fixed bundle whose physical integration has completed, including an empty world.
    [[nodiscard]] uint64_t GetCompletedFixedStepIndex() const noexcept
    {
        return CurrentWorld().simulation.completedFixedStepIndex;
    }
    [[nodiscard]] uint64_t GetPublishedFixedStepIndex() const noexcept
    {
        return CurrentWorld().simulation.publishedFixedStepIndex;
    }
    [[nodiscard]] bool HasPendingFixedStep() const noexcept
    {
        return CurrentWorld().simulation.fixedPhase != RuntimeWorld::FixedPhase::Idle;
    }

    [[nodiscard]] size_t GetLastColliderSyncCandidateCount() const
    {
        return static_cast<size_t>(m_lastFrameProfile.colliderSyncCandidates);
    }

    [[nodiscard]] size_t GetLastRigidbodySyncCandidateCount() const
    {
        return static_cast<size_t>(m_lastFrameProfile.rigidbodySyncCandidates);
    }

    [[nodiscard]] size_t GetLastInterpolationCandidateCount() const
    {
        return static_cast<size_t>(m_lastFrameProfile.interpolationCandidates);
    }

    /// Monotonic Transform storage revision used by snapshot consumers.
    /// Reading it is O(1) and does not resolve or copy any Transform data.
    [[nodiscard]] uint64_t GetGlobalTransformSerial() const;
    /// Render-facing revision. Unlike the ECS-global serial, this excludes
    /// editor-camera and detached-object mutations that cannot affect a scene
    /// publication.
    [[nodiscard]] uint64_t GetRenderTransformRevision() const noexcept
    {
        return CurrentWorld().render.renderTransformRevision;
    }

    /// Render-facing revision for dynamic draw-call payloads that do not
    /// affect transforms or visibility, such as a skinned bone palette.
    [[nodiscard]] uint64_t GetRenderContentRevision() const noexcept
    {
        return CurrentWorld().render.renderContentRevision;
    }

    // ========================================================================
    // DontDestroyOnLoad
    // ========================================================================

    /// @brief Mark a GameObject hierarchy so it survives runtime scene loads.
    ///
    /// Child requests are promoted to their root. The root is transferred at
    /// the next lifecycle safe point to a dedicated runtime Scene, preserving
    /// object/component identity without replaying lifecycle callbacks.
    /// Calls in Edit Mode are ignored; this is runtime state, never authored
    /// project data.
    /// Unity: Object.DontDestroyOnLoad(gameObject)
    void DontDestroyOnLoad(GameObject *gameObject);

    /// Flush queued promotions before an in-place active Scene document swap.
    /// The persistent Scene remains outside the transaction and therefore is
    /// not replaced by Scene::DeserializeDocument.
    void PrepareActiveSceneReplacement();

    [[nodiscard]] Scene *GetRuntimePersistentScene() const noexcept
    {
        const auto *world = QueryWorld();
        return world ? world->scenes.persistent.get() : nullptr;
    }

    [[nodiscard]] GameObject *FindRuntimeObjectByID(uint64_t id) const;
    [[nodiscard]] GameObject *FindRuntimeObject(const std::string &name) const;
    [[nodiscard]] GameObject *FindRuntimeObjectWithTag(const std::string &tag) const;
    [[nodiscard]] std::vector<GameObject *> FindRuntimeObjectsWithTag(const std::string &tag) const;
    [[nodiscard]] std::vector<GameObject *> FindRuntimeObjectsInLayer(int layer) const;

    /// Move one root hierarchy between loaded Scenes without cloning or
    /// replaying lifecycle callbacks. Unity: SceneManager.MoveGameObjectToScene.
    void MoveGameObjectToScene(GameObject *gameObject, Scene *destination);

    [[nodiscard]] bool IsRuntimeScene(const Scene *scene) const noexcept
    {
        auto *world = scene ? scene->GetRuntimeWorld() : nullptr;
        return world && (scene == world->scenes.persistent.get() ||
                         world->scenes.loadedSet.find(const_cast<Scene *>(scene)) != world->scenes.loadedSet.end());
    }

    // ========================================================================
    // Editor support
    // ========================================================================

#if !defined(INFERNUX_RUNTIME_MINIMAL_HOST)
    /// @brief Get the editor camera controller
    [[nodiscard]] EditorCameraController &GetEditorCameraController()
    {
        return m_editorCamera;
    }
#endif

    /// @brief Is the scene in play mode?
    [[nodiscard]] bool IsPlaying() const
    {
        return CurrentWorld().simulation.isPlaying;
    }

    /// @brief Enter play mode.
    ///
    /// Resets the fixed-step accumulator (only on a fresh Play, not on resume),
    /// flips internal flags, calls `Scene::Start()` on the active scene, and
    /// force-syncs every Jolt body to its current Transform so the first frame
    /// runs against authored positions instead of stale editor values.
    void Play();

    /// @brief Publish the active Scene into an already-running play session.
    ///
    /// Runtime scene replacement keeps SceneManager in play mode, so it must
    /// rebuild the same transform/physics state that a fresh Play() creates.
    /// This is an engine lifecycle hook, not a gameplay scene-loading API.
    void StartActiveSceneForPlay();

    /// Publish one newly loaded additive Scene into the current play session
    /// without resetting World time or replaying other resident Scenes.
    void StartSceneForPlay(Scene *scene);

    /// @brief Exit play mode.
    ///
    /// Flips `isPlaying`/`isPaused` to false, fires the play-state-changed
    /// callback, and destroys the runtime persistent Scene
    /// (DontDestroyOnLoad does NOT outlive a play session). Scene snapshot restore is the responsibility
    /// of the Python `PlayModeManager.exit_play_mode` flow — Stop() itself
    /// does not deserialize anything.
    void Stop();

    /// @brief Set a callback that fires when Play()/Stop() transitions occur.
    void SetPlayStateChangedCallback(std::function<void(bool)> cb)
    {
        m_onPlayStateChanged = std::move(cb);
    }

    /// @brief Pause play mode
    void Pause();

    /// @brief Step exactly one frame while paused (Update + LateUpdate + EndFrame).
    /// Does nothing if not currently paused and playing.
    void Step(float unscaledDeltaTime);
    struct RuntimeStepRequest
    {
        uint64_t worldId;
        uint64_t simulationEpoch;
        float unscaledDeltaTime;
    };
    // One owner-boundary admission; no callback runs until every member is queued.
    void RequestRuntimeSteps(const std::vector<RuntimeStepRequest> &requests);

    struct RuntimeStepGroup
    {
        struct Member
        {
            uint64_t worldId;
            uint64_t simulationEpoch;
            uint64_t logicalFrame;
            uint64_t frameCount;
        };
        std::vector<Member> members;
    };
    enum class RuntimeStepStatus
    {
        Pending,
        Completed,
        Cancelled
    };
    // An empty group consumed the command without enrolling a world. A missing
    // group leaves the command queued behind a previously admitted Step.
    [[nodiscard]] std::optional<RuntimeStepGroup> RequestPausedRuntimeStep(std::optional<float> delta);
    [[nodiscard]] RuntimeStepStatus ObservePausedRuntimeStep(const RuntimeStepGroup &group) const;
    [[nodiscard]] bool NeedsPausedStepObservation() const noexcept { return m_pausedStepObservationPending; }
    void SetPausedStepObservationPending(bool pending) noexcept { m_pausedStepObservationPending = pending; }

    [[nodiscard]] bool IsPaused() const
    {
        return CurrentWorld().simulation.isPaused;
    }

    [[nodiscard]] bool IsStepping() const noexcept
    {
        return CurrentWorld().simulation.isStepping || CurrentWorld().simulation.pausedStepPending ||
               CurrentWorld().simulation.stepFrameOpen;
    }
    [[nodiscard]] bool HasPendingRuntimeSteps() const noexcept
    {
        return std::any_of(m_runtimeWorlds.begin(), m_runtimeWorlds.end(), [](const auto &world) {
            return world->simulation.isStepping || world->simulation.pausedStepPending ||
                   world->simulation.stepFrameOpen;
        });
    }
    /// Actual native callback dispatch, excluding a logical Step awaiting results.
    [[nodiscard]] bool IsExecutingStep() const noexcept
    {
        return CurrentWorld().simulation.isStepping;
    }
    void RetainStepFrame() noexcept
    {
        if (CurrentWorld().simulation.isStepping)
            CurrentWorld().simulation.stepFrameOpen = true;
    }
    [[nodiscard]] uint64_t GetStepPermissionIndex() const noexcept
    {
        // A logical frame permit is distinct even when it contains zero Fixed bundles.
        return CurrentWorld().simulation.pausedStepPending ? CurrentWorld().frame.stepLogicalFrameTarget
                                                           : CurrentWorld().frame.generation;
    }

    /// @brief Get the fixed physics timestep in seconds.
    [[nodiscard]] float GetFixedTimeStep() const
    {
        return HasPendingFixedStep() ? CurrentWorld().simulation.admittedFixedDeltaTime
                                     : CurrentWorld().simulation.fixedTimeStep;
    }

    /// @brief Set the fixed physics timestep in seconds.
    void SetFixedTimeStep(float value)
    {
        if (!std::isfinite(value) || value < 0.001f)
            throw std::invalid_argument("fixed time step must be finite and at least 0.001 seconds");
        CurrentWorld().simulation.fixedTimeStep = value;
        CurrentWorld().simulation.maxFixedDeltaTime =
            std::max(CurrentWorld().simulation.maxFixedDeltaTime, CurrentWorld().simulation.fixedTimeStep);
    }

    /// @brief Get the max clamped frame delta used by the fixed-step accumulator.
    [[nodiscard]] float GetMaxFixedDeltaTime() const
    {
        return CurrentWorld().simulation.maxFixedDeltaTime;
    }

    /// @brief Set the max clamped frame delta used by the fixed-step accumulator.
    void SetMaxFixedDeltaTime(float value)
    {
        if (!std::isfinite(value) || value < CurrentWorld().simulation.fixedTimeStep)
            throw std::invalid_argument("max fixed delta time must be finite and not less than the fixed time step");
        CurrentWorld().simulation.maxFixedDeltaTime = value;
    }

    /// @brief Global gameplay time scale. Zero keeps Update running with dt=0
    ///        while suspending fixed-step simulation.
    [[nodiscard]] float GetTimeScale() const
    {
        return CurrentWorld().simulation.timeScale;
    }
    void SetTimeScale(float value)
    {
        if (!std::isfinite(value) || value < 0.0f)
            throw std::invalid_argument("time scale must be finite and non-negative");
        CurrentWorld().simulation.timeScale = value;
    }

    /// @brief Scaled simulation time at the current fixed step.
    [[nodiscard]] double GetFixedTime() const
    {
        return CurrentWorld().simulation.fixedTime;
    }

    /// @brief Real time represented by completed fixed steps.
    [[nodiscard]] double GetFixedUnscaledTime() const
    {
        return CurrentWorld().simulation.fixedUnscaledTime;
    }

    // ========================================================================
    // Callbacks
    // ========================================================================

    using SceneCallback = std::function<void(Scene *)>;

    using RuntimeLifecycleBeginCallback = std::function<void()>;
    using RuntimeLifecyclePhaseCallback = std::function<void(float)>;
    using RuntimeLifecycleEndCallback = std::function<void()>;

    /// Native frame boundaries that sit between the Python lifecycle phases.
    /// These are observations of the existing production flow; emitting a
    /// barrier must never perform a second transform/physics/render operation.
    enum class RuntimeFrameBarrier
    {
        FixedScript,
        PhysicsPostScript,
        TransformToPhysics,
        PhysicsSimulation,
        PhysicsToTransform,
        TransformResolve,
        FinalTransformResolve,
        AnimationEvaluation,
        AnimationTimeline,
        RenderExtraction,
        RenderGraph,
        SnapshotPublication,
        PendingDestroy,
        RenderSubmitted,
        RenderPresented,
        UpdateScript,
        LateScript,
    };
    using RuntimeFrameBarrierCallback = std::function<void(RuntimeFrameBarrier)>;
    using RuntimeResultConsumerCallback = std::function<bool(RuntimeFrameBarrier)>;

    /// Install the shared Python lifecycle bridge used by Editor and Player.
    /// The bridge is called at the real simulation phase boundaries. A single
    /// begin/end pair surrounds one native frame; fixed callbacks may occur
    /// zero or more times between them.
    void SetRuntimeLifecycleCallbacks(RuntimeLifecycleBeginCallback beginFrame,
                                      RuntimeLifecyclePhaseCallback fixedUpdate, RuntimeLifecyclePhaseCallback update,
                                      RuntimeLifecyclePhaseCallback lateUpdate,
                                      RuntimeLifecyclePhaseCallback editorUpdate, RuntimeLifecycleEndCallback endFrame);
    void SetRuntimeFrameBarrierCallback(RuntimeFrameBarrierCallback callback, bool trackedWorldWork = false);
    /// Keep physics-to-Transform observations active for the lifetime of a compute binding.
    [[nodiscard]] std::shared_ptr<const void> RetainRuntimeTransformConsumer(uint64_t worldId);
    void SetRuntimeResultConsumerCallback(RuntimeResultConsumerCallback callback, bool trackedWorldWork = false);
    void SetRuntimeResultConsumersPresent(bool present) noexcept
    {
        CurrentWorld().lifecycle.runtimeResultConsumersPresent = present;
    }
    void SetRuntimePhysicsPreparationPending(uint64_t worldId, bool pending) noexcept;
    /// Publish the immutable Python phase plan consumed by the native frame
    /// driver. Python still owns arbitrary user-callable objects; native code
    /// owns phase ordering, rejects stale revisions, and retains phase counts
    /// without scanning Python component structure every frame.
    void SetRuntimeLifecyclePlan(uint64_t revision, size_t fixedUpdateCount, size_t updateCount,
                                 size_t animationUpdateCount, size_t lateUpdateCount) noexcept;
    void SetRuntimeLifecycleWorkAvailable(bool available) noexcept;
    void EmitRuntimeFrameBarrier(RuntimeFrameBarrier barrier) const;
    /// Required result gate, independent of observational phase notifications.
    bool RuntimeResultsReady(RuntimeFrameBarrier boundary) const;
    void ClearRuntimeLifecycleCallbacks();

    [[nodiscard]] bool HasRuntimeLifecycleCallbacks() const noexcept
    {
        return m_runtimeLifecycleSchedulerEnabled;
    }

    void OnSceneLoaded(SceneCallback callback)
    {
        m_onSceneLoaded = callback;
    }
    void OnSceneUnloaded(SceneCallback callback)
    {
        m_onSceneUnloaded = callback;
    }

    // ========================================================================
    // Component registries
    // ========================================================================

    /// Clear MeshRenderer registry (called on scene unload / deserialize).
    void ClearComponentRegistries(Scene *sceneBeingRebuilt = nullptr);

    /// Pre-allocate MeshRenderer registry storage for bulk creation.
    void ReserveRendererCapacity(size_t count);

    /// Coalesce renderer-registry invalidation while a public bulk operation
    /// creates or updates many otherwise ordinary GameObjects.
    void BeginRendererRegistryTransaction();
    void EndRendererRegistryTransaction();

    /// Register a MeshRenderer so rendering can iterate it directly.
    void RegisterMeshRenderer(MeshRenderer *renderer);

    /// Unregister a MeshRenderer (e.g. OnDisable / destruction).
    void UnregisterMeshRenderer(MeshRenderer *renderer);

    /// Bump the renderable cache version after a registered MeshRenderer
    /// changes mesh/material state without leaving the registry.
    void NotifyMeshRendererChanged(MeshRenderer *renderer);

    /// Bump dynamic render content without forcing a structural rebuild.
    void NotifyMeshRendererContentChanged(MeshRenderer *renderer);
    /// Track only changed poses; commit after all cameras have submitted.
    void QueueSkinPoseHistoryCommit(SkinnedMeshRenderer *renderer);
    void CommitSkinPoseHistories();
    void RegisterSkeletonBone(Transform *bone, SkeletonInstance *skeleton);
    void NotifySkeletonBoneChanged(Transform *bone);
    void ForgetSkeletonBone(Transform *bone);
    void ReleaseSkeletonBones(SkeletonInstance *skeleton, const std::vector<Transform *> &bones);
    void QueueSkeletonPose(SkeletonInstance *skeleton);
    void PublishSkeletonPoses();
    void CollectPresentationWorldTransforms(std::vector<Transform *> &world) const;
    void CollectPresentationViewTransforms(std::vector<Transform *> &world) const;
    void CollectPendingSkeletonTransforms(std::vector<Transform *> &bones) const;

    /// Publish procedural vertex/bounds changes without rebuilding the
    /// renderer registry. Camera caches must recull these updates even when
    /// the owning Transform did not move.
    void NotifyMeshRendererGeometryChanged(MeshRenderer *renderer);

    /// Read-only access to the active mesh renderers registry.
    [[nodiscard]] const std::vector<MeshRenderer *> &GetActiveMeshRenderers() const
    {
        return CurrentWorld().render.activeMeshRenderers;
    }

    /// Monotonic counter bumped when a MeshRenderer is registered/unregistered.
    [[nodiscard]] uint64_t GetMeshRendererVersion() const
    {
        return CurrentWorld().render.meshRendererVersion;
    }

    /// Register a Light so lighting can iterate it directly.
    void RegisterLight(Light *light);

    /// Unregister a Light (e.g. OnDisable / destruction).
    void UnregisterLight(Light *light);

    /// Read-only access to the active lights registry.
    [[nodiscard]] const std::vector<Light *> &GetActiveLights() const
    {
        return CurrentWorld().render.activeLights;
    }

  private:
    friend class SceneCommitToken;
    friend class PhysicsWorld;

    SceneManager();
    ~SceneManager() = default;
    void AdvanceFrameTime(float unscaledDeltaTime, float scaledDeltaTime);
    void UpdateHostFrame(float deltaTime);
    void UpdateCurrentWorld(float deltaTime);
    void RecordHostFrame(RuntimeWorld &world, float deltaTime, bool automaticHost = false);
    [[nodiscard]] bool CanAdmitRuntimeFrame(const RuntimeWorld &world) const noexcept;
    [[nodiscard]] float ConsumeFrameDeltaTime(RuntimeWorld &world, float deltaTime) const noexcept;
    bool ServiceCurrentWorldFrame();
    bool IsRuntimeFrameWaitingForPhysics(const RuntimeWorld &world) const;
    FrameWorkFacts DescribeRuntimeFrames();
    bool AdvanceRuntimeFrame(bool gpu, uint64_t worldId);
    bool ServicePausedAuthorPresentation();
    void NotifyPhysicsPresentation();
    void UnbindRuntimeFrameWork() noexcept;
    void PauseCurrentWorld();
    void PlayCurrentWorld();
    void StopCurrentWorld();
    void ResetFrameTime();
    void ResetFrameDelta();
    void ContinueRuntimeUpdate();
    void ContinueRuntimeLateUpdate();
    void AdmitRuntimeFrame(RuntimeWorld::FrameAdmission admission);
    void ContinuePausedStep();
    void BeginRuntimePhaseScenes();
    bool BeginRuntimeLifecycleFrame();
    void CloseRuntimeFrame(bool completed);
    void CompleteRuntimeFrame();
    bool EndRuntimeFrame(bool completeStep);
    void FinalizeRuntimeTransforms(bool completed);
    bool TryPublishRuntimeFrame();

    /// Walk all colliders in the active scene and sync transforms to Jolt.
    /// Uses a global transform serial to skip entirely when no transforms changed.
    void SyncCollidersToPhysics(float fixedDeltaTime = 0.0f);

    /// Flush pending broadphase additions (batched from Collider::AddToBroadphase).
    /// Also rebuilds the BVH tree when new bodies were added.
    void FlushPendingBroadphase();

    /// Force-sync ALL collider body positions to their current Transform,
    /// including dynamic bodies (which SyncCollidersToPhysics normally skips).
    /// Called once at the start of play to fix stale editor-mode positions.
    void ForceAllBodiesToCurrentTransform();

    /// Activate dynamic (non-kinematic) rigidbodies in one Scene, or in the
    /// complete World when scene is null.

    /// Execute the one authoritative fixed-script/physics bundle. Both normal
    /// play and paused single-step use this path so transform synchronization,
    /// Jolt stepping and lifecycle callbacks cannot run twice in one step.
    bool RunFixedSimulationStep(bool useRuntimeScheduler, const SimulationState &admittedState);
    bool CanBatchResidentFixedTicks(RuntimeWorld &world);
    uint32_t ResidentFixedTickLimit(RuntimeWorld &world);
    void InvalidatePhysicsSkeletonPoses();

    Scene *EnsureRuntimePersistentScene();
    void FlushPersistentPromotions();
    void ClearRuntimePersistentScene();
    void RestoreResidentComponentRegistries(Scene *sceneBeingRebuilt = nullptr);
    void UpdateRuntimeScenePlayingState(bool playing);

    struct RuntimeWorldInitialSettings
    {
        float fixedTimeStep;
        float maxFixedDeltaTime;
        float timeScale;
        glm::vec3 gravity;
        Random::Snapshot random;
        std::vector<std::array<uint64_t, 4>> colliderPairs;
    };
    [[nodiscard]] RuntimeWorldInitialSettings CaptureAuthoringWorldSettings() const;
    void RefreshThreadDefaultRandomStorage() const;
    std::optional<RuntimeWorldInitialSettings> m_initialRuntimeWorldSettings;
    std::unique_ptr<RuntimeWorld> m_authoringWorld;
    std::vector<std::unique_ptr<RuntimeWorld>> m_runtimeWorlds;
    std::unordered_map<uint64_t, size_t> m_publishedWorldSlots;
    uint64_t m_publishedWorldOrderRevision = 0;
    [[nodiscard]] size_t PublishedWorldSlot(uint64_t id) const noexcept;
    void RefreshPublishedWorldSlots(size_t first);
    std::vector<std::unique_ptr<RuntimeWorld>> m_preparingWorlds;
    // Preparing identities that have not materialized a graph/domain yet.
    // This is the native collection's reservation phase, never a Python world table.
    std::vector<std::shared_ptr<RuntimeWorldHandle>> m_reservedWorlds;
    // Lightweight terminal metadata for status panels in the current Play only.
    std::vector<std::shared_ptr<RuntimeWorldHandle>> m_terminalWorldHandles;
    uint64_t m_managementSessionSequence = 0;
    uint64_t m_activeManagementSession = 0;
    std::vector<std::unique_ptr<RuntimeWorld>> m_retiringWorlds;
    std::function<void(uint64_t)> m_runtimeWorldBeginRetirementCallback;
    std::function<void(uint64_t)> m_runtimeWorldRetirementCallback;
    uint64_t m_nextRuntimeWorldId = 0;
    FrameWorkOwner *m_runtimeFrameWork = nullptr;
    uint64_t m_runtimeFrameSource = 0;
    uint64_t m_runtimeContinuationNanoseconds = 0;
    double m_runtimeFramePeriod = 0;
    double m_runtimeFrameNow = 0;
    bool m_runtimeFrameVSync = false;
    bool m_runtimeHasRenderOpportunity = false;
    bool m_pausedStepObservationPending = false;
    std::function<void()> m_runtimeInput;
    std::function<bool(RuntimeWorld &)> m_runtimeFramePublication;
    std::function<bool(RuntimeWorld &)> m_pausedAuthorPublication;
    std::function<void(uint64_t)> m_runtimeFrameRetirement;
    std::function<bool(RuntimeWorld &)> m_runtimeFramePresentation;
    std::vector<std::unique_ptr<Scene>> m_previewScenes;

#if !defined(INFERNUX_RUNTIME_MINIMAL_HOST)
    // Editor camera (exists even when no scene is loaded)
    std::unique_ptr<GameObject> m_editorCameraObject;
    Camera *m_editorCameraComponent = nullptr;
    EditorCameraController m_editorCamera;
#endif

    // Host real time is independent from World simulation clocks.
    std::chrono::steady_clock::time_point m_startupTime = std::chrono::steady_clock::now();

    // Callbacks
    SceneCallback m_onSceneLoaded;
    SceneCallback m_onSceneUnloaded;
    /// Called from Play()/Stop() so the renderer can bypass idle sleep.
    std::function<void(bool)> m_onPlayStateChanged;

    RuntimeLifecycleBeginCallback m_runtimeLifecycleBegin;
    RuntimeLifecyclePhaseCallback m_runtimeLifecycleFixedUpdate;
    RuntimeLifecyclePhaseCallback m_runtimeLifecycleUpdate;
    RuntimeLifecyclePhaseCallback m_runtimeLifecycleLateUpdate;
    RuntimeLifecyclePhaseCallback m_runtimeLifecycleEditorUpdate;
    RuntimeLifecycleEndCallback m_runtimeLifecycleEnd;
    RuntimeFrameBarrierCallback m_runtimeFrameBarrier;
    RuntimeResultConsumerCallback m_runtimeResultConsumer;
    bool m_runtimeFrameBarrierTracksWorldWork = false;
    bool m_runtimeResultConsumerTracksWorldWork = false;
    bool m_runtimeLifecycleSchedulerEnabled = false;
    FrameProfile m_lastFrameProfile;
};

} // namespace infernux
