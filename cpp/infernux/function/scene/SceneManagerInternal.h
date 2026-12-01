#pragma once

#include "SceneManager.h"
#if !defined(INFERNUX_RUNTIME_MINIMAL_HOST)
#include "EditorCameraController.h"
#include <SDL3/SDL.h>
#endif
#include "TransformECSStore.h"
#include <chrono>
#include <core/log/InxLog.h>
#include <exception>
#include <functional>
#include <platform/input/InputManager.h>
#include <stdexcept>

namespace infernux
{

using ProfileClock = std::chrono::high_resolution_clock;

inline double GameFrameClockSeconds() noexcept
{
    return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count();
}

inline uint64_t GameFrameClockNanoseconds() noexcept
{
    return static_cast<uint64_t>(
        std::chrono::duration_cast<std::chrono::nanoseconds>(std::chrono::steady_clock::now().time_since_epoch())
            .count());
}

inline double ProfileMsSince(ProfileClock::time_point start) noexcept
{
    return std::chrono::duration<double, std::milli>(ProfileClock::now() - start).count();
}

struct ScenePhaseTimer
{
    double *milliseconds;
    const ProfileClock::time_point start = milliseconds ? ProfileClock::now() : ProfileClock::time_point{};

    ~ScenePhaseTimer()
    {
        if (milliseconds)
            *milliseconds += ProfileMsSince(start);
    }
};

struct FixedSimulationExecutionScope
{
    bool &active;
    explicit FixedSimulationExecutionScope(bool &executing) : active(executing)
    {
        if (active)
            throw std::logic_error("a fixed simulation step cannot be reentered");
        active = true;
    }
    ~FixedSimulationExecutionScope()
    {
        active = false;
    }
};

// The host may leave before EndRuntimeFrame when preparation throws. Own the
// same CPU author-cache/lifecycle closure at every real frame/retirement entry.
// This does not publish a frame, advance physics, or replay a callback.
struct RuntimeLifecycleScopeEnd
{
    RuntimeWorld &world;
    std::function<void()> callback;
    void Close()
    {
        if (TransformECSStore::Instance().IsFrameCacheActive())
            (void)TransformECSStore::Instance().EndFrameCache();
        if (world.lifecycle.runtimeLifecycleFrameOpen) {
            world.lifecycle.runtimeLifecycleFrameOpen = false;
            if (callback)
                callback();
        }
    }
    ~RuntimeLifecycleScopeEnd() noexcept(false)
    {
        if (!std::uncaught_exceptions()) {
            Close();
            return;
        }
        try {
            Close();
        } catch (const std::exception &error) {
            INXLOG_ERROR("Runtime frame closure failed while preserving original exception: ", error.what());
        } catch (...) {
            INXLOG_ERROR("Runtime frame closure failed while preserving original exception");
        }
    }
};

struct RuntimeLogicPhaseProfile
{
    RuntimeWorld::FrameState &frame;
    double &hostMilliseconds;
    const uint64_t generation = frame.generation;
    const ProfileClock::time_point start = ProfileClock::now();

    ~RuntimeLogicPhaseProfile()
    {
        const double elapsed = ProfileMsSince(start);
        hostMilliseconds += elapsed;
        if (frame.generation == generation)
            frame.logicMilliseconds += elapsed;
    }
};

#if !defined(INFERNUX_RUNTIME_MINIMAL_HOST)
inline void UpdateCapturedEditorCamera(EditorCameraController &controller, float deltaTime)
{
    InputManager &input = InputManager::Instance();
    const bool captured = input.IsEditorMouseCaptureActive();
    if (!captured)
        return;
    const bool rightDown = input.GetEditorMouseButton(1);
    const bool middleDown = input.GetEditorMouseButton(2);
    const auto [deltaX, deltaY] = input.ConsumeEditorMouseDelta();
    const auto key = [&input, rightDown](SDL_Scancode scancode) {
        return rightDown && input.GetKey(static_cast<int>(scancode));
    };
    controller.ProcessInput(deltaTime, rightDown, middleDown, deltaX, deltaY, key(SDL_SCANCODE_W), key(SDL_SCANCODE_A),
                            key(SDL_SCANCODE_S), key(SDL_SCANCODE_D), key(SDL_SCANCODE_Q), key(SDL_SCANCODE_E),
                            key(SDL_SCANCODE_LSHIFT) || key(SDL_SCANCODE_RSHIFT));
}
#endif

} // namespace infernux
