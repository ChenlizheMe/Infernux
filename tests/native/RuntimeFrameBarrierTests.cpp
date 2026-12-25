#include <Infernux.h>
#include <function/scene/GameObject.h>
#include <function/scene/Scene.h>
#include <function/scene/SceneManager.h>
#include <function/scene/Transform.h>
#include <function/scene/TransformECSStore.h>
#include <function/scene/physics/PhysicsECSStore.h>
#include <function/scene/physics/PhysicsWorld.h>
#include <platform/input/InputManager.h>
#include <SDL3/SDL_events.h>

#include "BroadphaseQueuePublicationTests.h"
#include "CompoundColliderPublicationTests.h"
#include "PhysicsQueryDefaultMaskTests.h"
#include "TransformHierarchyPublicationTests.h"
#include "TransformWorldBatchTests.h"
#include <array>
#include <cassert>
#include <chrono>
#include <filesystem>
#include <iostream>
#include <memory>
#include <stdexcept>
#include <vector>

using infernux::GameObject;
using infernux::PhysicsECSStore;
using infernux::Scene;
using infernux::SceneManager;
using infernux::Transform;
using infernux::TransformECSStore;

namespace
{
// Physics services belong to the engine. Each publication run uses the public
// headless startup/cleanup lifecycle, including the query-mask reinitializations.
class PhysicsPublicationGpuFixture
{
  public:
    PhysicsPublicationGpuFixture()
    {
        const auto stamp = std::chrono::steady_clock::now().time_since_epoch().count();
        m_projectPath =
            std::filesystem::temp_directory_path() / ("infernux-physics-publication-" + std::to_string(stamp));
        if (!std::filesystem::create_directory(m_projectPath))
            throw std::runtime_error("Could not create isolated physics publication project");
    }

    ~PhysicsPublicationGpuFixture()
    {
        ShutdownPhysics();
        infernux::JobSystem::Shutdown();
        std::error_code ignored;
        std::filesystem::remove_all(m_projectPath, ignored);
    }

    void InitializePhysics()
    {
        m_engine = std::make_unique<infernux::Infernux>(INFERNUX_TEST_PHYSICS_ARCHIVE_DIR, infernux::RuntimeMode::Headless);
        m_engine->InitHeadless(infernux::FromFsPath(m_projectPath), "", {}, true);
    }

    void ShutdownPhysics()
    {
        if (!m_engine)
            return;
        m_engine->Exit();
        m_engine->Cleanup();
        m_engine.reset();
    }

  private:
    std::filesystem::path m_projectPath;
    std::unique_ptr<infernux::Infernux> m_engine;
};
} // namespace

int main() try
{
    infernux::FrameWorkOwner hostClock([] { return uint64_t{0}; });
    SceneManager &manager = SceneManager::Instance();
    using Barrier = SceneManager::RuntimeFrameBarrier;

    std::vector<Barrier> observed;
    int beginCount = 0;
    int fixedUpdateCount = 0;
    int updateCount = 0;
    int lateUpdateCount = 0;
    int editorUpdateCount = 0;
    int endCount = 0;
    bool recordInput = false;
    using KeyState = std::array<bool, 3>;
    std::vector<KeyState> fixedInputs, updateInputs;
    auto &input = infernux::InputManager::Instance();
    const auto sampleKey = [&input] {
        return KeyState{input.GetKey(SDL_SCANCODE_K), input.GetKeyDown(SDL_SCANCODE_K),
                        input.GetKeyUp(SDL_SCANCODE_K)};
    };
    const auto poll = [&](float elapsed, bool hasRenderOpportunity = false, infernux::GameFramePacing pacing = {}) {
        hostClock.BeginOpportunity();
        manager.ServiceRuntimeFrames(hostClock, elapsed, false, pacing, hasRenderOpportunity);
        hostClock.AdvanceLate([] { return infernux::FrameGpuAvailability::Ready; });
        hostClock.EndOpportunity();
    };
    manager.SetRuntimeFrameBarrierCallback([&observed](Barrier barrier) { observed.push_back(barrier); });

    // Engine-phase notifications are observable even when no script
    // lifecycle frame is open. Render-facing services use these barriers in
    // Edit Mode and in scenes without script components.
    manager.EmitRuntimeFrameBarrier(Barrier::TransformToPhysics);
    assert((observed == std::vector<Barrier>{Barrier::TransformToPhysics}));
    observed.clear();

    manager.CreateScene("RuntimeFrameBarrierTests");
    assert(manager.AuthoringWorld().simulation.resetDeltaTimeOnNextFrame);
    poll(0.25f);
    assert(!manager.AuthoringWorld().simulation.resetDeltaTimeOnNextFrame);
    manager.PrepareActiveSceneReplacement();
    assert(manager.AuthoringWorld().simulation.resetDeltaTimeOnNextFrame);
    poll(0.25f);
    assert(!manager.AuthoringWorld().simulation.resetDeltaTimeOnNextFrame);
    observed.clear();
    manager.SetRuntimeLifecycleCallbacks(
        [&beginCount] { ++beginCount; },
        [&](float) {
            ++fixedUpdateCount;
            if (recordInput)
                fixedInputs.push_back(sampleKey());
        },
        [&](float) {
            ++updateCount;
            if (recordInput)
                updateInputs.push_back(sampleKey());
        },
        [&lateUpdateCount](float) { ++lateUpdateCount; },
        [&editorUpdateCount](float) { ++editorUpdateCount; }, [&endCount] { ++endCount; });

    // Installing the lifecycle bridge alone must not dispatch script phases
    // in a scene with no script components, while engine barriers remain
    // authoritative and observable.
    manager.Update(0.0f);
    manager.EndFrame();
    manager.EmitRuntimeFrameBarrier(Barrier::RenderExtraction);
    assert(beginCount == 0);
    assert(editorUpdateCount == 0);
    assert(endCount == 0);
    assert((observed == std::vector<Barrier>{Barrier::FinalTransformResolve, Barrier::AnimationTimeline,
                                             Barrier::PendingDestroy, Barrier::RenderExtraction}));
    observed.clear();

    manager.SetRuntimeLifecycleWorkAvailable(true);
    // Production begin_frame publishes this immutable summary before the
    // native driver dispatches any phase callback.
    manager.SetRuntimeLifecyclePlan(1, 1, 1, 0, 1);
    manager.Update(0.0f);
    assert(beginCount == 1);
    assert(editorUpdateCount == 1);
    assert(endCount == 0);

    manager.EndFrame();
    manager.EmitRuntimeFrameBarrier(Barrier::RenderExtraction);
    manager.EmitRuntimeFrameBarrier(Barrier::RenderGraph);
    manager.EmitRuntimeFrameBarrier(Barrier::SnapshotPublication);
    assert((observed == std::vector<Barrier>{Barrier::FinalTransformResolve, Barrier::AnimationTimeline,
                                             Barrier::PendingDestroy, Barrier::RenderExtraction, Barrier::RenderGraph,
                                             Barrier::SnapshotPublication}));
    assert(endCount == 1);

    // Exercise the empty-scene simulation and publisher completion protocol.
    // This data-only publisher accepts a complete F; it does not pretend to
    // record a renderer graph or generate its separate Host notifications.
    observed.clear();
    manager.SetRuntimeFramePublicationCallbacks([](infernux::RuntimeWorld &) { return true; }, {});
    const auto playRuntimeScene = [&manager] {
        auto &world = manager.BeginRuntimeWorld();
        {
            const infernux::WorldExecutionScope scope(&world);
            manager.CreateScene("RuntimeFrameBarrierTestsRuntime");
            const bool published = manager.PublishRuntimeWorld(world.id);
            assert(published);
        }
        manager.SetRuntimeLifecycleWorkAvailable(true);
        manager.SetRuntimeLifecyclePlan(1, 1, 1, 0, 1);
        manager.Play();
    };
    playRuntimeScene();
    assert(manager.GetRuntimeFrameCount() == 0);
    assert(manager.GetPrimaryRuntimeWorld()->simulation.resetDeltaTimeOnNextFrame);
    manager.Update(manager.GetFixedTimeStep());
    assert(manager.GetRuntimeFrameCount() == 0);
    manager.LateUpdate(manager.GetFixedTimeStep());
    manager.EndFrame();
    assert(manager.GetRuntimeFrameCount() == 1);
    assert(fixedUpdateCount == 1);
    assert(updateCount == 1);
    assert(lateUpdateCount == 1);
    assert((observed == std::vector<Barrier>{
                            Barrier::TransformToPhysics,
                            Barrier::PhysicsSimulation,
                            Barrier::PhysicsToTransform,
                            Barrier::TransformResolve,
                            Barrier::AnimationEvaluation,
                            Barrier::FinalTransformResolve,
                            Barrier::AnimationTimeline,
                            Barrier::PendingDestroy,
                            Barrier::SnapshotPublication,
                        }));
    assert(endCount == 2);
    manager.Stop();
    const bool retired1 = manager.CollectRetiredRuntimeWorlds();
    assert(retired1);
    assert(manager.GetRuntimeFrameCount() == 0);

    // The production accumulator may run zero or multiple fixed steps in one
    // rendered frame. A long frame is clamped once, time scale changes the
    // real-time frequency. Paused Step admits one new logical frame through
    // that same accumulator, including zero or multiple fixed steps.
    observed.clear();
    beginCount = 0;
    fixedUpdateCount = 0;
    updateCount = 0;
    lateUpdateCount = 0;
    endCount = 0;
    manager.SetFixedTimeStep(0.02f);
    manager.SetMaxFixedDeltaTime(0.05f);
    manager.SetTimeScale(1.0f);
    const auto runFrame = [&manager](float deltaTime) {
        manager.Update(deltaTime);
        manager.LateUpdate(deltaTime);
        manager.EndFrame();
    };

    playRuntimeScene();
    runFrame(0.01f);
    assert(fixedUpdateCount == 0);
    runFrame(0.01f);
    assert(fixedUpdateCount == 1);
    runFrame(1.0f);
    assert(fixedUpdateCount == 3);
    assert(manager.GetFixedTime() > 0.059 && manager.GetFixedTime() < 0.061);
    manager.Stop();
    const bool retired2 = manager.CollectRetiredRuntimeWorlds();
    assert(retired2);

    fixedUpdateCount = 0;
    manager.SetTimeScale(0.0f);
    playRuntimeScene();
    runFrame(1.0f);
    assert(fixedUpdateCount == 0);
    assert(manager.GetFixedTime() == 0.0);

    manager.SetTimeScale(2.0f);
    runFrame(0.01f);
    assert(fixedUpdateCount == 1);
    assert(manager.GetFixedTime() > 0.019 && manager.GetFixedTime() < 0.021);
    assert(manager.GetFixedUnscaledTime() > 0.009 && manager.GetFixedUnscaledTime() < 0.011);
    manager.Pause();
    runFrame(1.0f);
    assert(fixedUpdateCount == 1);
    manager.Step(0.016f);
    assert(fixedUpdateCount == 1); // Admission does not execute callbacks.
    runFrame(0.0f);
    assert(fixedUpdateCount == 2);
    assert(manager.GetFixedTime() > 0.039 && manager.GetFixedTime() < 0.041);
    assert(manager.GetFixedUnscaledTime() > 0.019 && manager.GetFixedUnscaledTime() < 0.021);
    const auto steppedFrame = manager.GetRuntimeFrameCount();
    manager.Step(0.0f);
    runFrame(0.0f);
    assert(manager.GetRuntimeFrameCount() == steppedFrame + 1);
    assert(fixedUpdateCount == 2);
    manager.Step(0.016f);
    runFrame(0.0f);
    assert(manager.GetRuntimeFrameCount() == steppedFrame + 2);
    assert(fixedUpdateCount == 4);
    assert(manager.GetFixedTime() > 0.079 && manager.GetFixedTime() < 0.081);
    assert(manager.GetFixedUnscaledTime() > 0.039 && manager.GetFixedUnscaledTime() < 0.041);
    manager.Stop();
    const bool retired3 = manager.CollectRetiredRuntimeWorlds();
    assert(retired3);
    manager.SetTimeScale(1.0f);
    manager.SetMaxFixedDeltaTime(1.0f / 3.0f);
    manager.SetFixedTimeStep(1.0f / 64.0f);
    uint64_t publishedFrame = 0;
    manager.SetRuntimeFramePublicationCallbacks(
        [&](infernux::RuntimeWorld &world) {
            publishedFrame = world.simulation.frameTime.frameCount;
            return true;
        },
        {});
    playRuntimeScene();
    const auto initialUpdates = updateCount, initialLates = lateUpdateCount, initialFixed = fixedUpdateCount;
    input.BeginFrame();
    poll(1.0f, true);
    const auto firstPublication = publishedFrame;
    assert(firstPublication > 0 && updateCount == initialUpdates + 1 && lateUpdateCount == initialLates + 1);
    assert(manager.GetFrameDeltaTime() == 0.0f);
    recordInput = true;
    std::vector<KeyState> uiButtons;
    manager.SetRuntimeInputCallback([&] {
        const auto mouse = input.GetGameMouseFrameState(0);
        uiButtons.push_back({std::get<4>(mouse), std::get<5>(mouse), std::get<6>(mouse)});
    });
    for (unsigned i = 0; i < 8; ++i) {
        input.BeginFrame();
        if (i == 0 || i == 4) {
            input.ProcessPointerButtonEvent(0, i == 0);
            SDL_Event key{};
            key.type = i == 0 ? SDL_EVENT_KEY_DOWN : SDL_EVENT_KEY_UP;
            key.key.scancode = SDL_SCANCODE_K;
            input.ProcessSDLEvent(key);
        }
        poll(1.0f / 256.0f, true);
    }
    assert(publishedFrame == firstPublication && updateCount == initialUpdates + 1 && fixedUpdateCount == initialFixed);
    assert(manager.GetQueuedSimulationSeconds() == 8.0 / 256.0);
    manager.FinishRuntimeRenderOpportunity();
    input.BeginFrame();
    poll(0.0f, true);
    assert(publishedFrame == firstPublication + 1 && updateCount == initialUpdates + 2 &&
           lateUpdateCount == initialLates + 2 && fixedUpdateCount == initialFixed + 2);
    assert((fixedInputs == std::vector<KeyState>{{false, false, false}, {true, true, false}}));
    assert((updateInputs == std::vector<KeyState>{{false, true, true}}));
    assert(uiButtons == updateInputs);
    manager.FinishRuntimeRenderOpportunity();
    input.BeginFrame();
    poll(1.0f / 64.0f, true);
    assert(publishedFrame == firstPublication + 2 && fixedInputs.size() == 3 && updateInputs.size() == 2);
    assert((fixedInputs.back() == KeyState{false, false, true}));
    assert((updateInputs.back() == KeyState{false, false, false}));
    assert(uiButtons == updateInputs);
    // A paused results page still accepts a stationary click followed by
    // a quiet Host sample. Neither edge may replay on the following frame.
    manager.SetTimeScale(0.f);
    for (bool down : {true, false}) {
        input.BeginFrame();
        input.ProcessPointerButtonEvent(0, down);
        poll(1.f / 256.f, true);
    }
    manager.FinishRuntimeRenderOpportunity();
    input.BeginFrame();
    poll(1.f / 256.f, true);
    assert((uiButtons.size() == 3 && uiButtons.back() == KeyState{false, true, true}));
    manager.FinishRuntimeRenderOpportunity();
    input.BeginFrame();
    poll(1.f / 256.f, true);
    assert((uiButtons.size() == 4 && uiButtons.back() == KeyState{false, false, false}));
    manager.SetRuntimeInputCallback({});
    manager.SetTimeScale(1.f);
    recordInput = false;
    // A wait across several Host samples has one game's catch-up ceiling.
    poll(0.125f, true);
    assert(manager.GetQueuedSimulationSeconds() == 0.125);
    for (unsigned i = 1; i < 4; ++i)
        poll(0.125f, true);
    assert(publishedFrame == firstPublication + 4);
    assert(manager.GetQueuedSimulationSeconds() == static_cast<double>(manager.GetMaxFixedDeltaTime()));
    // Coalesced time behind a full display queue cannot advance the next
    // simulation frame until this World's screen has been consumed.
    poll(0.f, true, {60.f, true});
    auto *pacedWorld = manager.GetPrimaryRuntimeWorld();
    assert(pacedWorld && pacedWorld->frame.awaitingRenderDecision);
    pacedWorld->frame.nextAutomaticStart = 0.0;
    assert(manager.GetSecondsUntilNextPacedFrame() == 0.0);
    assert(manager.GetSecondsUntilNextPacedFrame(pacedWorld->id + 1) == 0.0);
    assert(manager.GetSecondsUntilNextPacedFrame(pacedWorld->id) > 0.001);
    manager.FinishRuntimeRenderOpportunity();
    assert(manager.GetSecondsUntilNextPacedFrame(pacedWorld->id) == 0.0);
    manager.Stop();
    const bool retiredAfterRender = manager.CollectRetiredRuntimeWorlds();
    assert(retiredAfterRender);
    playRuntimeScene();
    manager.PrepareActiveSceneReplacement();
    bool firstPixelsReady = false;
    manager.SetRuntimeFramePresentationCallback([&](infernux::RuntimeWorld &) { return firstPixelsReady; });
    manager.StartActiveSceneForPlay(true);
    const auto updatesBeforeReveal = updateCount;
    const auto fixedTimeBeforeReveal = manager.GetFixedTime();
    const auto frameBeforeReveal = manager.CurrentWorld().simulation.frameTime.frameCount;
    poll(0.25f, true);
    assert(publishedFrame == frameBeforeReveal);
    poll(0.25f, true);
    assert(updateCount == updatesBeforeReveal && manager.GetFixedTime() == fixedTimeBeforeReveal &&
           manager.GetQueuedSimulationSeconds() == 0.0);
    firstPixelsReady = true;
    poll(0.25f, true);
    assert(updateCount == updatesBeforeReveal + 1 && manager.GetFrameDeltaTime() == 0.0f);
    manager.Stop();
    assert(manager.CollectRetiredRuntimeWorlds());
    manager.SetRuntimeFramePresentationCallback({});
    manager.SetFixedTimeStep(0.02f);
    manager.SetRuntimeFramePublicationCallbacks({}, {});
    observed.clear();

    // Frame-cache commits retain mutation origin. A physics-authored root pose
    // must not feed the same Rigidbody back into transform-to-physics sync,
    // while descendants still observe their inherited world-space change.
    Scene *scene = manager.GetActiveScene();
    assert(scene);
    GameObject *root = scene->CreateGameObject("PhysicsPoseRoot");
    GameObject *child = scene->CreateGameObject("PhysicsPoseChild");
    child->SetParent(root, true);
    auto &transforms = TransformECSStore::Instance();
    std::vector<Transform *> invalidated;
    bool authoredRotationInvalidated = false;
    unsigned authoredNotifications = 0;
    transforms.SetInvalidationObserver([&](Transform *transform, const Transform *physicsSource,
                                           const Transform *authoredSource, bool rotationAuthored) {
        invalidated.push_back(transform);
        if (authoredSource)
            ++authoredNotifications;
        authoredRotationInvalidated |= !physicsSource && authoredSource && rotationAuthored;
    });
    transforms.SyncSceneWorldMatrices(scene);
    transforms.BeginFrameCache();
    transforms.SetCachedWorldPoseFromPhysics(root->GetTransform()->GetECSHandle().index, glm::vec3(1.0f, 2.0f, 3.0f),
                                             glm::quat(1.0f, 0.0f, 0.0f, 0.0f), true);
    const uint64_t revisionBeforePhysicsPose = manager.GetRenderTransformRevision();
    const bool publishedPhysicsPose = transforms.EndFrameCache();
    assert(publishedPhysicsPose);
    manager.PublishPhysicsTransformsToRenderer();
    assert(manager.GetRenderTransformRevision() != revisionBeforePhysicsPose);
    assert((invalidated == std::vector<Transform *>{child->GetTransform()}));

    invalidated.clear();
    transforms.BeginFrameCache();
    root->GetTransform()->SetPosition(glm::vec3(2.0f, 3.0f, 4.0f));
    assert(!transforms.EndFrameCache());
    assert((invalidated == std::vector<Transform *>{root->GetTransform(), child->GetTransform()}));

    // A physical rotation alongside an authored position clears rotation
    // caches without granting an authored rotation to children.
    invalidated.clear();
    transforms.BeginFrameCache();
    root->GetTransform()->SetPosition(glm::vec3(3.0f, 4.0f, 5.0f));
    transforms.SetCachedWorldPoseFromPhysics(root->GetTransform()->GetECSHandle().index, glm::vec3(3.0f, 4.0f, 5.0f),
                                             glm::angleAxis(0.3f, glm::vec3(0, 1, 0)), true);
    assert(transforms.EndFrameCache());
    assert(!authoredRotationInvalidated);
    assert((invalidated == std::vector<Transform *>{root->GetTransform(), child->GetTransform()}));

    // Fixed drains only the physics notification. Another fixed step must
    // still see a later edit and rendering must still see the entire subtree.
    invalidated.clear();
    authoredNotifications = 0;
    transforms.BeginFrameCache();
    static unsigned consumed = 0;
    const auto countPose = [](Transform *, bool) { ++consumed; };
    root->GetTransform()->SetPosition(glm::vec3(4.0f, 5.0f, 6.0f));
    transforms.ConsumeAuthoredPoseWrites(countPose);
    transforms.ConsumeAuthoredPoseWrites(countPose);
    assert(consumed == 1);
    root->GetTransform()->SetPosition(glm::vec3(5.0f, 6.0f, 7.0f));
    transforms.ConsumeAuthoredPoseWrites(countPose);
    assert(consumed == 2);
    assert(!transforms.EndFrameCache());
    assert(authoredNotifications == 0);
    assert((invalidated == std::vector<Transform *>{root->GetTransform(), child->GetTransform()}));

    transforms.BeginFrameCache();
    root->GetTransform()->SetPosition(glm::vec3(6.0f, 7.0f, 8.0f));
    transforms.ConsumeAuthoredPoseWrites(countPose);
    root->GetTransform()->SetPosition(glm::vec3(7.0f, 8.0f, 9.0f));
    assert(!transforms.EndFrameCache());
    assert(authoredNotifications == 2);

    // Runtime authoring and bulk Instantiate may allocate transforms after
    // BeginFrameCache(). Every frame-cache array must grow in lockstep so the
    // new slot can be written and committed in the same frame.
    invalidated.clear();
    transforms.BeginFrameCache();
    GameObject *runtimeCreated = scene->CreateGameObject("CreatedDuringFrameCache");
    runtimeCreated->GetTransform()->SetPosition(glm::vec3(7.0f, 8.0f, 9.0f));
    assert(!transforms.EndFrameCache());
    assert(runtimeCreated->GetTransform()->GetPosition() == glm::vec3(7.0f, 8.0f, 9.0f));
    assert((invalidated == std::vector<Transform *>{runtimeCreated->GetTransform()}));

    transforms.SetInvalidationObserver([](Transform *transform, const Transform *physicsSource,
                                          const Transform *authoredSource, bool rotationAuthored) {
        auto *gameObject = transform ? transform->GetGameObject() : nullptr;
        if (gameObject)
            PhysicsECSStore::Instance().MarkGameObjectDirty(gameObject, physicsSource, authoredSource,
                                                            rotationAuthored);
    });

    TestTransformHierarchyPublication(*scene);
    TestTransformWorldBatchPublication(*scene);

    manager.ClearRuntimeLifecycleCallbacks();
    manager.EmitRuntimeFrameBarrier(Barrier::SnapshotPublication);
    assert(observed.empty());

    int selfClearingBarriers = 0;
    manager.SetRuntimeFrameBarrierCallback([&](Barrier) {
        ++selfClearingBarriers;
        manager.SetRuntimeFrameBarrierCallback({});
    });
    manager.EmitRuntimeFrameBarrier(Barrier::RenderGraph);
    manager.EmitRuntimeFrameBarrier(Barrier::SnapshotPublication);
    assert(selfClearingBarriers == 1);
    int selfClearingEnds = 0;
    manager.SetRuntimeLifecycleCallbacks([] {}, [](float) {}, [](float) {}, [](float) {}, [](float) {},
                                         [&] {
                                             ++selfClearingEnds;
                                             manager.ClearRuntimeLifecycleCallbacks();
                                         });
    manager.SetRuntimeLifecycleWorkAvailable(true);
    manager.SetRuntimeLifecyclePlan(0, 0, 0, 0, 0);
    manager.Update(0.0f);
    manager.EndFrame();
    manager.EndFrame();
    assert(selfClearingEnds == 1);
    manager.UnloadAllScenes();
    try {
        TestBroadphaseQueuePublication();
        PhysicsPublicationGpuFixture physics;
        const auto initializePhysics = [&] { physics.InitializePhysics(); };
        const auto shutdownPhysics = [&] { physics.ShutdownPhysics(); };
        TestCompoundColliderPublication(initializePhysics, shutdownPhysics);
        TestPhysicsQueryDefaultMask(initializePhysics, shutdownPhysics);
    } catch (const std::exception &error) {
        std::cerr << "Physics publication test failed: " << error.what() << std::endl;
        return 1;
    }
    return 0;
}
catch (const std::exception &error)
{
    std::cerr << "Runtime frame barrier test failed: " << error.what() << std::endl;
    return 1;
}
