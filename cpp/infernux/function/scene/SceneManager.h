#pragma once

#if !defined(INFERNUX_RUNTIME_MINIMAL_HOST)
#include "EditorCameraController.h"
#endif
#include "RuntimeWorld.h"
#include "Scene.h"
#include "SceneManagerTypes.h"
#include "WorldSnapshot.h"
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
#include <thread>
#include <tuple>
#include <unordered_map>
#include <unordered_set>
#include <vector>

namespace infernux
{

class Component;
class MeshRenderer;
class SkinnedMeshRenderer;
class SkeletonInstance;
class FrameWorkOwner;
struct FrameWorkFacts;
class Light;

/// Singleton coordinating authoring/runtime worlds, scenes, frame pacing, and component registries.
class SceneManager
{
  public:
    using FrameProfile = SceneFrameProfile;
    using SimulationState = std::tuple<uint64_t, bool, bool, uint64_t, bool>;
    using RuntimeStepRequest = SceneRuntimeStepRequest;
    using RuntimeStepGroup = SceneRuntimeStepGroup;
    using RuntimeStepStatus = SceneRuntimeStepStatus;
    using SceneCallback = std::function<void(Scene *)>;
    using RuntimeLifecycleBeginCallback = std::function<void()>;
    using RuntimeLifecyclePhaseCallback = std::function<void(float)>;
    using RuntimeLifecycleEndCallback = std::function<void()>;
    using RuntimeFrameBarrier = SceneRuntimeFrameBarrier;
    using RuntimeFrameBarrierCallback = std::function<void(RuntimeFrameBarrier)>;
    using RuntimeResultConsumerCallback = std::function<bool(RuntimeFrameBarrier)>;

    static SceneManager &Instance();

    SceneManager(const SceneManager &) = delete;
    SceneManager &operator=(const SceneManager &) = delete;

    [[nodiscard]] bool IsOwnerThreadOrUnset() const noexcept
    {
        return m_ownerThread == std::thread::id{} || m_ownerThread == std::this_thread::get_id();
    }
    [[nodiscard]] Component *FindComponentAcrossWorlds(uint64_t componentId) const noexcept;
    void ForEachLiveWorldStores(const std::function<void(WorldStoreBundle &)> &visitor);

    // World ownership and lifecycle
    [[nodiscard]] RuntimeWorld &CurrentWorld() noexcept;
    [[nodiscard]] const RuntimeWorld &CurrentWorld() const noexcept;
    [[nodiscard]] const RuntimeWorld *QueryWorld() const noexcept;
    [[nodiscard]] uint64_t GetCurrentRuntimeWorldId() const noexcept;
    [[nodiscard]] RuntimeWorld &AuthoringWorld() noexcept
    {
        return *m_authoringWorld;
    }
    [[nodiscard]] const RuntimeWorld &AuthoringWorld() const noexcept
    {
        return *m_authoringWorld;
    }
    [[nodiscard]] bool IsPhysicsAuthoringWorld(const RuntimeWorld &world) const noexcept;
    [[nodiscard]] RuntimeWorld *FindRuntimeWorld(uint64_t id) const noexcept;
    [[nodiscard]] RuntimeWorld *GetPrimaryRuntimeWorld() const noexcept;
    [[nodiscard]] std::vector<uint64_t> GetRuntimeWorldIds() const;
    [[nodiscard]] std::vector<std::shared_ptr<RuntimeWorldHandle>> GetPublishedRuntimeWorldHandles() const;
    [[nodiscard]] bool IsPreparingRuntimeWorld(const RuntimeWorld &world) const noexcept;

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

    // Scene management and object lookup
    Scene *CreateScene(const std::string &name);
    Scene *CreatePreviewScene(const std::string &name);
    void ClosePreviewScene(Scene *scene);
    [[nodiscard]] const std::vector<std::unique_ptr<Scene>> &GetPreviewScenes() const noexcept
    {
        return m_previewScenes;
    }
    void SetActiveScene(Scene *scene);
    [[nodiscard]] Scene *GetActiveScene() const;
    void MarkActiveSceneTemporalDiscontinuity() noexcept;
    void UnloadScene(Scene *scene);
    void UnloadAllScenes();
    bool MoveSceneAdjacent(uint64_t draggedWorldId, uint64_t targetWorldId, bool after);
    void Shutdown();

    [[nodiscard]] Scene *GetScene(const std::string &name) const;
    [[nodiscard]] Scene *GetSceneByWorldId(uint64_t worldId) const noexcept;
    [[nodiscard]] Scene *GetSceneAt(size_t index) const;
    [[nodiscard]] const std::vector<std::unique_ptr<Scene>> &GetAllScenes() const;
    [[nodiscard]] size_t GetSceneCount() const;

    void DontDestroyOnLoad(GameObject *gameObject);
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
    void MoveGameObjectToScene(GameObject *gameObject, Scene *destination);
    [[nodiscard]] bool IsRuntimeScene(const Scene *scene) const noexcept;

    // Frame pacing, simulation, and transform synchronization
    void Start();
    void Update(float deltaTime);
    void ServiceRuntimeFrames(FrameWorkOwner &work, float hostDeltaTime, bool explicitDelta = false,
                              GameFramePacing pacing = {}, bool hasRenderOpportunity = false);
    void FinishRuntimeRenderOpportunity(const std::function<bool(const RuntimeWorld &)> &acceptsNextFrame = {});
    [[nodiscard]] bool IsRuntimeFramePaced() const noexcept
    {
        return m_runtimeFramePeriod > 0;
    }
    [[nodiscard]] uint64_t GetTotalRuntimeFrameCount() const noexcept;
    [[nodiscard]] double GetSecondsUntilNextPacedFrame(uint64_t queuedDisplayWorld = 0) const noexcept;
    void RecordPresentedWorldFrame(uint64_t worldId, uint64_t simulationEpoch, uint64_t completedWorldFrame,
                                   uint64_t acceptedNs) noexcept;
    [[nodiscard]] std::vector<RuntimeWorld::FixedStepTimingSample> GetFixedStepTimings() const;
    void ContinueRuntimeFrames(FrameWorkOwner &work, std::chrono::steady_clock::time_point pacingDeadline,
                               bool graphicsOpportunityUnused, bool gameAwaitingDesktop = false);
    [[nodiscard]] bool HasPendingRuntimeContinuation() const noexcept
    {
        return m_runtimeContinuationNanoseconds != 0;
    }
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

    void EnsurePhysicsQueriesCurrent();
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
    void EndFrame(bool completeStep = true);

    void SyncTransforms();
    void SyncDraggedTransforms(float motionDeltaTime, bool requestPresentation = true);
    void RequestPausedAuthorPresentation();
    void NotifyAuthorPresentationChanged(GameObject *owner = nullptr);
    void BeginPresentationAssetObservation(const std::unordered_set<std::string> &materials);
    void ObservePresentationAsset(const std::string &guid);
    void PublishAuthoredTransformsToPhysics();
    void PublishPhysicsTransformsToRenderer() noexcept;
    void PublishPhysicsStateToRenderer();

    [[nodiscard]] const FrameProfile &GetLastFrameProfile() const
    {
        return m_lastFrameProfile;
    }
    [[nodiscard]] size_t GetPendingRuntimeFrameCount() const noexcept;
    [[nodiscard]] double GetQueuedSimulationSeconds() const noexcept;
    [[nodiscard]] uint64_t GetRuntimeFrameCount() const noexcept
    {
        return CurrentWorld().simulation.runtimeFrameCount;
    }
    [[nodiscard]] uint64_t GetSimulationEpoch() const noexcept
    {
        return CurrentWorld().simulation.simulationEpoch;
    }
    [[nodiscard]] SimulationState GetSimulationState() const noexcept;
    [[nodiscard]] uint64_t GetFixedStepIndex() const noexcept
    {
        return CurrentWorld().simulation.fixedStepIndex;
    }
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
        const auto phase = CurrentWorld().simulation.fixedPhase;
        return phase != RuntimeWorld::FixedPhase::Idle && phase != RuntimeWorld::FixedPhase::Failed;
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
    [[nodiscard]] uint64_t GetGlobalTransformSerial() const;
    [[nodiscard]] uint64_t GetRenderTransformRevision() const noexcept
    {
        return CurrentWorld().render.renderTransformRevision;
    }
    [[nodiscard]] uint64_t GetRenderContentRevision() const noexcept
    {
        return CurrentWorld().render.renderContentRevision;
    }
    [[nodiscard]] uint64_t GetRenderMeshMaterialRevision() const noexcept
    {
        return CurrentWorld().render.renderMeshMaterialRevision;
    }

#if !defined(INFERNUX_RUNTIME_MINIMAL_HOST)
    [[nodiscard]] EditorCameraController &GetEditorCameraController()
    {
        return m_editorCamera;
    }
#endif

    // Play controls and time settings
    [[nodiscard]] bool IsPlaying() const
    {
        return CurrentWorld().simulation.isPlaying;
    }
    void Play();
    void StartActiveSceneForPlay(bool presentBeforeUpdate = false);
    void StartSceneForPlay(Scene *scene);
    void Stop();
    void SetPlayStateChangedCallback(std::function<void(bool)> cb)
    {
        m_onPlayStateChanged = std::move(cb);
    }
    void Pause();
    void Step(float unscaledDeltaTime);
    [[nodiscard]] WorldSnapshot SaveWorldSnapshot(uint64_t worldId = 0);
    void RestoreWorldSnapshot(uint64_t worldId, const WorldSnapshot &snapshot);
    size_t ResetWorldsMasked(const std::vector<uint64_t> &worldIds, const std::vector<uint8_t> &mask,
                             const std::vector<const WorldSnapshot *> &snapshots);
    size_t ResetWorldsGpuPhysicsMasked(const std::vector<uint64_t> &worldIds,
                                       const std::shared_ptr<rhi::ComputeBuffer> &maskBuffer, uint64_t maskByteOffset,
                                       uint32_t maskMode, const std::vector<const WorldSnapshot *> &snapshots);
    size_t StepWorldsParallel(const std::vector<uint64_t> &worldIds, float deltaTime, bool runFixedUpdate = true);
    void RequestRuntimeSteps(const std::vector<RuntimeStepRequest> &requests);
    [[nodiscard]] std::optional<RuntimeStepGroup> RequestPausedRuntimeStep(std::optional<float> delta);
    [[nodiscard]] RuntimeStepStatus ObservePausedRuntimeStep(const RuntimeStepGroup &group) const;
    [[nodiscard]] bool NeedsPausedStepObservation() const noexcept
    {
        return m_pausedStepObservationPending;
    }
    void SetPausedStepObservationPending(bool pending) noexcept
    {
        m_pausedStepObservationPending = pending;
    }
    [[nodiscard]] bool IsPaused() const
    {
        return CurrentWorld().simulation.isPaused;
    }
    [[nodiscard]] bool IsStepping() const noexcept
    {
        return CurrentWorld().simulation.isStepping || CurrentWorld().simulation.pausedStepPending ||
               CurrentWorld().simulation.stepFrameOpen;
    }
    [[nodiscard]] bool HasPendingRuntimeSteps() const noexcept;
    [[nodiscard]] bool IsExecutingStep() const noexcept
    {
        return CurrentWorld().simulation.isStepping;
    }
    void RetainStepFrame() noexcept
    {
        if (CurrentWorld().simulation.isStepping)
            CurrentWorld().simulation.stepFrameOpen = true;
    }
    [[nodiscard]] uint64_t GetStepPermissionIndex() const noexcept;
    [[nodiscard]] float GetFixedTimeStep() const;
    void SetFixedTimeStep(float value);
    [[nodiscard]] float GetMaxFixedDeltaTime() const
    {
        return CurrentWorld().simulation.maxFixedDeltaTime;
    }
    void SetMaxFixedDeltaTime(float value);
    [[nodiscard]] float GetTimeScale() const
    {
        return CurrentWorld().simulation.timeScale;
    }
    void SetTimeScale(float value);
    [[nodiscard]] double GetFixedTime() const
    {
        return CurrentWorld().simulation.fixedTime;
    }
    [[nodiscard]] double GetFixedUnscaledTime() const
    {
        return CurrentWorld().simulation.fixedUnscaledTime;
    }

    // Python lifecycle and synchronization hooks
    void SetRuntimeLifecycleCallbacks(RuntimeLifecycleBeginCallback beginFrame,
                                      RuntimeLifecyclePhaseCallback fixedUpdate, RuntimeLifecyclePhaseCallback update,
                                      RuntimeLifecyclePhaseCallback lateUpdate,
                                      RuntimeLifecyclePhaseCallback editorUpdate, RuntimeLifecycleEndCallback endFrame);
    void SetRuntimeFrameBarrierCallback(RuntimeFrameBarrierCallback callback, bool trackedWorldWork = false);
    [[nodiscard]] std::shared_ptr<const void> RetainRuntimeTransformConsumer(uint64_t worldId);
    void SetRuntimeResultConsumerCallback(RuntimeResultConsumerCallback callback, bool trackedWorldWork = false);
    void SetRuntimeResultConsumersPresent(bool present) noexcept
    {
        CurrentWorld().lifecycle.runtimeResultConsumersPresent = present;
    }
    void SetRuntimePhysicsPreparationPending(uint64_t worldId, bool pending) noexcept;
    void SetRuntimeLifecyclePlan(uint64_t revision, size_t fixedUpdateCount, size_t updateCount,
                                 size_t animationUpdateCount, size_t lateUpdateCount) noexcept;
    void SetRuntimeLifecycleWorkAvailable(bool available) noexcept;
    void EmitRuntimeFrameBarrier(RuntimeFrameBarrier barrier) const;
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

    // Renderer, skeleton, and light registries
    void ClearComponentRegistries(Scene *sceneBeingRebuilt = nullptr);
    void ReserveRendererCapacity(size_t count);
    void BeginRendererRegistryTransaction();
    void EndRendererRegistryTransaction();
    void RegisterMeshRenderer(MeshRenderer *renderer);
    void UnregisterMeshRenderer(MeshRenderer *renderer);
    void NotifyMeshRendererChanged(MeshRenderer *renderer);
    void NotifyMeshRendererContentChanged(MeshRenderer *renderer);
    void NotifyMeshRendererParameterChanged(MeshRenderer *renderer);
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
    void NotifyMeshRendererGeometryChanged(MeshRenderer *renderer);
    [[nodiscard]] const std::vector<MeshRenderer *> &GetActiveMeshRenderers() const
    {
        return CurrentWorld().render.activeMeshRenderers;
    }
    [[nodiscard]] uint64_t GetMeshRendererVersion() const
    {
        return CurrentWorld().render.meshRendererVersion;
    }
    void RegisterLight(Light *light);
    void UnregisterLight(Light *light);
    [[nodiscard]] const std::vector<Light *> &GetActiveLights() const
    {
        return CurrentWorld().render.activeLights;
    }

  private:
    friend class SceneCommitToken;
    friend class PhysicsWorld;
    friend class SceneRenderBridge;
    friend struct WorldSnapshot;
    using RuntimeWorldInitialSettings = SceneRuntimeWorldInitialSettings;

    SceneManager();
    ~SceneManager() = default;
    void InstallTransformObserver(RuntimeWorld &world);
    std::thread::id m_ownerThread{};
    void AdvanceFrameTime(float unscaledDeltaTime, float scaledDeltaTime);
    void UpdateHostFrame(float deltaTime);
    void UpdateCurrentWorld(float deltaTime);
    void RecordHostFrame(RuntimeWorld &world, float deltaTime, bool automaticHost = false);
    [[nodiscard]] bool CanAdmitRuntimeFrame(const RuntimeWorld &world) const noexcept;
    [[nodiscard]] float ConsumeFrameDeltaTime(RuntimeWorld &world, float deltaTime) const noexcept;
    bool ServiceCurrentWorldFrame();
    bool IsRuntimeFrameWaitingForPhysics(const RuntimeWorld &world) const;
    void ReportFailedPhysicsWorld(RuntimeWorld &world, const char *reason);
    FrameWorkFacts DescribeRuntimeFrames();
    bool AdvanceRuntimeFrame(bool gpu, uint64_t worldId);
    FrameWorkFacts DescribeRuntimeWorldRetirements() const;
    bool AdvanceRuntimeWorldRetirement(uint64_t worldId);
    void RetireOneRuntimeWorldScene(RuntimeWorld &world);
    bool ServicePausedAuthorPresentation();
    void NotifyPhysicsPresentation(bool invalidateCpuTransforms = true);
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

    void SyncCollidersToPhysics(float fixedDeltaTime = 0.0f);
    void FlushPendingBroadphase();
    void ForceAllBodiesToCurrentTransform();
    bool RunFixedSimulationStep(bool useRuntimeScheduler, const SimulationState &admittedState);
    RuntimeWorld::FixedStepTimingSample *FindOrCreateFixedStepTiming(RuntimeWorld &world, uint64_t stepIndex) noexcept;
    bool CanBatchResidentFixedTicks(RuntimeWorld &world);
    uint32_t ResidentFixedTickLimit(RuntimeWorld &world);
    void InvalidatePhysicsSkeletonPoses();

    Scene *EnsureRuntimePersistentScene();
    void FlushPersistentPromotions();
    void ClearRuntimePersistentScene();
    void RestoreResidentComponentRegistries(Scene *sceneBeingRebuilt = nullptr);
    void UpdateRuntimeScenePlayingState(bool playing);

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
    std::vector<std::shared_ptr<RuntimeWorldHandle>> m_reservedWorlds;
    std::vector<std::shared_ptr<RuntimeWorldHandle>> m_terminalWorldHandles;
    uint64_t m_managementSessionSequence = 0;
    uint64_t m_activeManagementSession = 0;
    std::vector<std::unique_ptr<RuntimeWorld>> m_retiringWorlds;
    std::function<void(uint64_t)> m_runtimeWorldBeginRetirementCallback;
    std::function<void(uint64_t)> m_runtimeWorldRetirementCallback;
    uint64_t m_nextRuntimeWorldId = 0;
    FrameWorkOwner *m_runtimeFrameWork = nullptr;
    uint64_t m_runtimeFrameSource = 0;
    uint64_t m_runtimeRetirementSource = 0;
    uint64_t m_runtimeContinuationNanoseconds = 0;
    mutable uint64_t m_lastRenderExtractionOpportunity = 0;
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
    std::unique_ptr<GameObject> m_editorCameraObject;
    Camera *m_editorCameraComponent = nullptr;
    EditorCameraController m_editorCamera;
#endif

    std::chrono::steady_clock::time_point m_startupTime = std::chrono::steady_clock::now();
    SceneCallback m_onSceneLoaded;
    SceneCallback m_onSceneUnloaded;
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

#include "SceneManagerInline.inl"
