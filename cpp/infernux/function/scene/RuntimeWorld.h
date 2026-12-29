#pragma once

#include "WorldStoreBundle.h"
#include "physics/PhysicsInitializationTiming.h"

#include <algorithm>
#include <array>
#include <atomic>
#include <cmath>
#include <core/math/FrameTimeSmoothing.h>
#include <core/math/Random.h>
#include <core/types/GameFrameTiming.h>
#include <cstddef>
#include <cstdint>
#include <deque>
#include <limits>
#include <memory>
#include <optional>
#include <platform/input/InputManager.h>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <vector>

namespace infernux
{

class Scene;
enum class PhysicsBackend : uint8_t;
class MeshRenderer;
class SkinnedMeshRenderer;
class Transform;
class SkeletonInstance;
class Light;
struct PhysicsDomain;

/// Stable management identity. Survives graph/domain retirement while scripts retain it.
/// Reserved handles contain no Scene, PhysicsDomain, GPU allocation or Python graph.
struct RuntimeWorldHandle final
{
    const uint64_t id;
    std::string state = "preparing";
    std::string error;
    std::string retirementOutcome = "destroyed";
    bool displayInGame = true;
    bool pendingPrimary = false;
    bool destroyRequested = false;
    uint64_t managementSession = 0;
    explicit RuntimeWorldHandle(uint64_t identity) : id(identity)
    {
    }
};

/// Scene ownership and simulation state; device and submission services stay shared.
class RuntimeWorld final
{
  public:
    struct FrameTime
    {
        double time = 0.0;
        double unscaledTime = 0.0;
        float deltaTime = 0.0f;
        float unscaledDeltaTime = 0.0f;
        float smoothDeltaTime = 0.0f;
        uint64_t frameCount = 0;
    };

    struct FixedStepTimingSample
    {
        uint64_t stepIndex = 0;
        uint64_t simulationEpoch = 0;
        uint64_t logicalFrame = 0;
        uint32_t batchedTicks = 1;
        uint64_t admittedNs = 0;
        uint64_t fixedUpdateStartNs = 0;
        uint64_t fixedUpdateEndNs = 0;
        uint64_t physicsSubmitNs = 0;
        uint64_t physicsCompleteNs = 0;
        uint64_t physicsDeviceNs = 0;
        PhysicsInitializationTiming physicsInitialization;
        PhysicsSubmissionTiming physicsSubmission;
        uint64_t publishedNs = 0;
        uint64_t snapshotPublishedNs = 0;
        uint64_t presentAcceptedNs = 0;
    };

    enum class FixedPhase
    {
        Idle,
        SceneScripts,
        Control,
        Integration,
        Failed,
        Publication,
        PostNotification,
        PostStep
    };

    enum class FramePhase
    {
        Idle,
        Input,
        Fixed,
        Update,
        Late,
        Ready,
        Complete,
        Publish
    };

    struct TimedInputSample
    {
        double time;
        InputFrameLease input;
        bool deliverEvents;
    };

    struct FrameAdmission
    {
        FrameAdmission() = default;
        FrameAdmission(double unscaled, double scaled, InputFrameLease sample, bool automatic = false)
            : unscaledDeltaTime(unscaled), deltaTime(scaled), input(std::move(sample)), automaticHost(automatic),
              firstInputTime(scaled)
        {
        }

        double unscaledDeltaTime = 0;
        double deltaTime = 0;
        InputFrameLease input;
        bool automaticHost = false;
        size_t explicitFrames = 1;
        double firstInputTime = 0;
        std::vector<TimedInputSample> laterInputs;

        [[nodiscard]] const InputFrameLease &LatestInput() const noexcept
        {
            return laterInputs.empty() ? input : laterInputs.back().input;
        }

        void AppendAutomatic(FrameAdmission &sample, double maximumDeltaTime)
        {
            unscaledDeltaTime += sample.unscaledDeltaTime;
            deltaTime = (std::min)(deltaTime + sample.deltaTime, (std::max)(deltaTime, maximumDeltaTime));
            const auto &previous = LatestInput();
            // Equivalent held input keeps its earliest boundary. Real input
            // changes retain their original offset within the pending time.
            if (previous->sampleIdentity != sample.input->sampleIdentity &&
                !InputManager::CanCoalesceFrames(*previous, *sample.input))
                laterInputs.push_back({deltaTime, std::move(sample.input), sample.deltaTime > 0});
        }

        bool AppendIdenticalExplicit(const FrameAdmission &next)
        {
            if (automaticHost || next.automaticHost || unscaledDeltaTime != next.unscaledDeltaTime ||
                deltaTime != next.deltaTime || input->sampleIdentity != next.input->sampleIdentity ||
                (input != next.input && !InputManager::CanCoalesceFrames(*input, *next.input)))
                return false;
            ++explicitFrames;
            return true;
        }
    };

    struct FrameState
    {
        std::deque<FrameAdmission> pending;
        InputFrameLease input;
        std::shared_ptr<InputFrameReadState> inputReadState;
        FramePhase phase = FramePhase::Idle;
        uint64_t generation = 0;
        uint64_t automaticCompletionOpportunity = 0;
        double nextAutomaticStart = 0;
        double lastAutomaticStart = 0;
        double automaticRenderReadyTime = 0;
        double vsyncWaitTotalSeconds = 0;
        std::optional<GameFrameInterval> interval;
        double logicMilliseconds = 0;
        bool awaitingRenderDecision = false;
        std::vector<uint64_t> phaseScenes;
        size_t sceneCursor = 0;
        bool updateStarted = false;
        bool animationStarted = false;
        bool lateStarted = false;
        bool hadRuntimeLifecycleScope = false;
        uint64_t stepLogicalFrameTarget = 0;
        InputFrameLease stepInput;

        void ResetAutomaticTiming() noexcept
        {
            lastAutomaticStart = automaticRenderReadyTime = 0;
            interval.reset();
        }
    };

    struct SceneCollection
    {
        SceneCollection();
        ~SceneCollection();
        void Clear();

        std::vector<std::unique_ptr<Scene>> loaded;
        std::unordered_set<Scene *> loadedSet;
        Scene *active = nullptr;
        std::unique_ptr<Scene> persistent;
        std::vector<uint64_t> pendingPersistentRootIds;
        std::unordered_set<uint64_t> pendingPersistentRootIdSet;
    };

    enum class ScenePresentation : uint8_t
    {
        Inactive,
        Capture,
        AwaitPixels,
    };

    struct SimulationState
    {
        float fixedTimeStep = 1.0f / 50.0f; // 50 Hz default (Unity default)
        double fixedTimeAccumulator = 0.0;
        float maxFixedDeltaTime = 1.0f / 3.0f; // Unity Maximum Allowed Timestep default
        float timeScale = 1.0f;
        FrameTime frameTime;
        timing::FrameTimeSmoother frameTimeSmoother;
        bool resetDeltaTimeOnNextFrame = true;
        uint64_t deltaResetHostOpportunity = 0;
        double fixedTime = 0.0;
        double fixedUnscaledTime = 0.0;
        uint64_t simulationEpoch = 0;
        uint64_t fixedStepIndex = 0;
        uint64_t completedFixedStepIndex = 0;
        uint64_t publishedFixedStepIndex = 0;
        FixedPhase fixedPhase = FixedPhase::Idle;
        float admittedFixedDeltaTime = 0.0f;
        double admittedFixedUnscaledDeltaTime = 0.0;
        bool fixedHasPhysics = false;
        bool fixedExecuting = false;
        std::vector<uint64_t> fixedSceneWorlds;
        size_t fixedSceneCursor = 0;
        bool isPlaying = false;
        bool isPaused = false;
        bool isStepping = false;
        bool pausedStepPending = false;
        bool stepFrameOpen = false;
        float pausedStepUnscaledDeltaTime = 0.0f;
        bool startupPending = false;
        ScenePresentation scenePresentation = ScenePresentation::Inactive;
        // Cold physics belongs to the first Play episode. Consume this
        // reservation at first Play instead of invalidating its publication.
        bool initialPlayEpochReserved = false;
        uint64_t runtimeFrameCount = 0;
        static constexpr size_t kFixedStepTimingCapacity = 256;
        std::array<FixedStepTimingSample, kFixedStepTimingCapacity> fixedStepTimings{};
        size_t fixedStepTimingWrite = 0;
        size_t fixedStepTimingCount = 0;
    };

    struct LifecycleState
    {
        bool runtimeLifecycleWorkAvailable = false;
        bool runtimeResultConsumersPresent = false;
        bool runtimePhysicsPreparationPending = false;
        bool runtimeLifecycleFrameOpen = false;
        std::shared_ptr<const void> runtimeTransformConsumers;
        uint64_t runtimeLifecyclePlanRevision = 0;
        size_t runtimeLifecycleFixedUpdateCount = 0;
        size_t runtimeLifecycleUpdateCount = 0;
        size_t runtimeLifecycleAnimationUpdateCount = 0;
        size_t runtimeLifecycleLateUpdateCount = 0;

        [[nodiscard]] bool HasTransformConsumers() const noexcept
        {
            return runtimeTransformConsumers.use_count() > 1;
        }
    };

    // Explicit authored edits own a display request, independently of logical F.
    struct PausedAuthorPresentation
    {
        uint64_t requested = 0;
        uint64_t published = 0;
        [[nodiscard]] bool Pending() const noexcept
        {
            return requested != published;
        }
    };

    struct RenderMembership
    {
        uint64_t renderTransformRevision = 1;
        uint64_t renderContentRevision = 1;
        uint64_t renderMeshMaterialRevision = 1;
        bool initialPhysicsPosesReady = false;

        // MeshRenderer component registry — populated by MeshRenderer OnEnable/OnDisable.
        // Avoids per-frame GetAllObjects() + dynamic_cast in CollectRenderables.
        std::vector<MeshRenderer *> activeMeshRenderers;
        std::unordered_set<MeshRenderer *> activeMeshRendererSet; // O(1) duplicate check
        std::unordered_map<MeshRenderer *, SkinnedMeshRenderer *> pendingSkinPoseHistoryCommits;
        std::unordered_map<Transform *, SkeletonInstance *> skeletonBoneOwners;
        std::vector<SkeletonInstance *> pendingSkeletonPoses;
        uint64_t meshRendererVersion = 0;
        uint32_t rendererRegistryTransactionDepth = 0;
        bool rendererRegistryTransactionDirty = false;

        // Light component registry — populated by Light OnEnable/OnDisable.
        // Avoids per-frame GetAllObjects() + GetComponent<Light>() in CollectLights/ComputeShadowVP.
        std::vector<Light *> activeLights;
    };

    static std::shared_ptr<RuntimeWorldHandle> ReserveHandle();
    explicit RuntimeWorld(std::shared_ptr<RuntimeWorldHandle> handle = nullptr);
    ~RuntimeWorld();
    void ClearPendingFrames()
    {
        frame.pending.clear();
        frame.nextAutomaticStart = 0;
        frame.ResetAutomaticTiming();
        queuedAutomaticSeconds = 0.0;
    }
    [[nodiscard]] PhysicsBackend GetPhysicsBackend() const noexcept;
    [[nodiscard]] bool HasGpuPhysicsComputeWork() const noexcept;
    RuntimeWorld(const RuntimeWorld &) = delete;
    RuntimeWorld &operator=(const RuntimeWorld &) = delete;
    RuntimeWorld(RuntimeWorld &&) = delete;
    RuntimeWorld &operator=(RuntimeWorld &&) = delete;

    const std::shared_ptr<RuntimeWorldHandle> handle;
    const uint64_t id;
    std::shared_ptr<Random::Storage> random = std::make_shared<Random::Storage>();
    std::atomic<size_t> executionScopes{0};
    bool retirementScenesComplete = false;
    bool transformPublicationPending = false;
    WorldStoreBundle stores;
    std::unique_ptr<PhysicsDomain> physics;
    SimulationState simulation;
    LifecycleState lifecycle;
    FrameState frame;
    PausedAuthorPresentation pausedAuthor;
    RenderMembership render;
    SceneCollection scenes;

    struct InputTimeline
    {
        std::deque<TimedInputSample> points;
        double acceptedTime = 0, fixedTime = 0;
        uint64_t lastUpdateSource = 0, lastFixedSource = 0;
        InputFrameLease held, latest, fixedInput;
        bool zeroScaledFrame = false;
        bool automaticFrame = false;
    };
    std::unique_ptr<InputTimeline> inputTimeline;
    double queuedAutomaticSeconds = 0.0;
};

/// A NoView UI query may suppress implicit authoring/primary selection.
/// Explicit execution scopes remain authoritative, including management work.
class WorldQueryScope final
{
  public:
    explicit WorldQueryScope(bool allowDefaultWorld) noexcept;
    ~WorldQueryScope();
    WorldQueryScope(const WorldQueryScope &) = delete;
    WorldQueryScope &operator=(const WorldQueryScope &) = delete;

    [[nodiscard]] static bool AllowsDefaultWorld() noexcept;

  private:
    bool m_previous;
};

/// Restore the caller's World after callbacks, including exceptional returns.
class WorldExecutionScope final
{
  public:
    explicit WorldExecutionScope(RuntimeWorld *world) noexcept;
    ~WorldExecutionScope();
    WorldExecutionScope(const WorldExecutionScope &) = delete;
    WorldExecutionScope &operator=(const WorldExecutionScope &) = delete;

    [[nodiscard]] static RuntimeWorld *Current() noexcept;

  private:
    RuntimeWorld *m_previous;
    RuntimeWorld *m_world;
    std::optional<InputReadScope> m_inputScope;
    std::optional<Random::StorageScope> m_randomScope;
};

} // namespace infernux
