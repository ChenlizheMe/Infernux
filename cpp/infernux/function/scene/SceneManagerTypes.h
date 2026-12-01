#pragma once

#include "RuntimeWorld.h"
#include <array>
#include <cstdint>
#include <functional>
#include <tuple>
#include <vector>

namespace infernux
{

class Scene;

struct SceneFrameProfile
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
    double finalizeTransformsMs = 0.0;
    double renderPublicationMs = 0.0;
    double renderWorldExtractionMs = 0.0;
    double renderViewCaptureMs = 0.0;
    double gpuFixedWaitMs = 0.0;
    double fixedSteps = 0.0;
    double colliderSyncCandidates = 0.0;
    double rigidbodySyncCandidates = 0.0;
    double interpolationCandidates = 0.0;
    double contactEvents = 0.0;
};

struct SceneRuntimeStepRequest
{
    uint64_t worldId;
    uint64_t simulationEpoch;
    float unscaledDeltaTime;
};

struct SceneRuntimeStepGroup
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

enum class SceneRuntimeStepStatus
{
    Pending,
    Completed,
    Cancelled
};

enum class SceneRuntimeFrameBarrier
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

struct SceneRuntimeWorldInitialSettings
{
    float fixedTimeStep;
    float maxFixedDeltaTime;
    float timeScale;
    glm::vec3 gravity;
    Random::Snapshot random;
    std::vector<std::array<uint64_t, 4>> colliderPairs;
};

} // namespace infernux
