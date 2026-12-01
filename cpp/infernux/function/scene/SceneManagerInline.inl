#pragma once

namespace infernux
{

inline Scene *SceneManager::GetActiveScene() const
{
    const auto *world = QueryWorld();
    return world ? world->scenes.active : nullptr;
}

inline void SceneManager::MarkActiveSceneTemporalDiscontinuity() noexcept
{
    if (CurrentWorld().scenes.active)
        CurrentWorld().scenes.active->MarkTemporalDiscontinuity();
}

inline Scene *SceneManager::GetSceneAt(size_t index) const
{
    const auto *world = QueryWorld();
    return world && index < world->scenes.loaded.size() ? world->scenes.loaded[index].get() : nullptr;
}

inline const std::vector<std::unique_ptr<Scene>> &SceneManager::GetAllScenes() const
{
    static const std::vector<std::unique_ptr<Scene>> empty;
    const auto *world = QueryWorld();
    return world ? world->scenes.loaded : empty;
}

inline size_t SceneManager::GetSceneCount() const
{
    const auto *world = QueryWorld();
    return world ? world->scenes.loaded.size() : 0;
}

inline size_t SceneManager::GetPendingRuntimeFrameCount() const noexcept
{
    size_t count = 0;
    if (const auto *world = QueryWorld())
        for (const auto &record : world->frame.pending)
            count += record.explicitFrames;
    return count;
}

inline bool SceneManager::IsRuntimeScene(const Scene *scene) const noexcept
{
    auto *world = scene ? scene->GetRuntimeWorld() : nullptr;
    return world && (scene == world->scenes.persistent.get() ||
                     world->scenes.loadedSet.find(const_cast<Scene *>(scene)) != world->scenes.loadedSet.end());
}

inline bool SceneManager::HasPendingRuntimeSteps() const noexcept
{
    return std::any_of(m_runtimeWorlds.begin(), m_runtimeWorlds.end(), [](const auto &world) {
        return world->simulation.isStepping || world->simulation.pausedStepPending || world->simulation.stepFrameOpen;
    });
}

inline uint64_t SceneManager::GetStepPermissionIndex() const noexcept
{
    return CurrentWorld().simulation.pausedStepPending ? CurrentWorld().frame.stepLogicalFrameTarget
                                                       : CurrentWorld().frame.generation;
}

inline float SceneManager::GetFixedTimeStep() const
{
    return HasPendingFixedStep() ? CurrentWorld().simulation.admittedFixedDeltaTime
                                 : CurrentWorld().simulation.fixedTimeStep;
}

inline void SceneManager::SetFixedTimeStep(float value)
{
    if (!std::isfinite(value) || value < 0.001f)
        throw std::invalid_argument("fixed time step must be finite and at least 0.001 seconds");
    CurrentWorld().simulation.fixedTimeStep = value;
    CurrentWorld().simulation.maxFixedDeltaTime =
        std::max(CurrentWorld().simulation.maxFixedDeltaTime, CurrentWorld().simulation.fixedTimeStep);
}

inline void SceneManager::SetMaxFixedDeltaTime(float value)
{
    if (!std::isfinite(value) || value < CurrentWorld().simulation.fixedTimeStep)
        throw std::invalid_argument("max fixed delta time must be finite and not less than the fixed time step");
    CurrentWorld().simulation.maxFixedDeltaTime = value;
}

inline void SceneManager::SetTimeScale(float value)
{
    if (!std::isfinite(value) || value < 0.0f)
        throw std::invalid_argument("time scale must be finite and non-negative");
    CurrentWorld().simulation.timeScale = value;
}

} // namespace infernux
