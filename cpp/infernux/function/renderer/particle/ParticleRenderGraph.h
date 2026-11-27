#pragma once

#include "ParticleGpuBounds.h"
#include "ParticleGpuMigrator.h"
#include "ParticleGpuProgramTypes.h"
#include "ParticleGpuRibbonTopology.h"
#include "ParticleGpuRuntime.h"
#include "ParticleGpuSpawnDomain.h"

#include <function/renderer/vk/RenderGraph.h>

#include <cstddef>
#include <cstdint>
#include <memory>
#include <string>
#include <string_view>
#include <vector>

namespace infernux::particle
{

/// Resource versions belong to one RenderGraph construction, independently
/// of the resident GPU domain shared by old and replacement graphs.
struct ParticleGpuGraphSpawnDomain::GraphResources
{
    vk::ResourceHandle burstRequests;
    vk::ResourceHandle consuming;
    vk::ResourceHandle metadata;
    vk::ResourceHandle parameters;
    vk::ResourceHandle playingRequests;
    vk::ResourceHandle playingStates;

    [[nodiscard]] bool IsValid() const noexcept;
    void DeclarePrepare(vk::PassBuilder &builder);
    void DeclareKernelWrite(vk::PassBuilder &builder);
    void DeclareInitRead(vk::PassBuilder &builder);
};

struct GpuParticleGraphOutputs
{
    vk::ResourceHandle instances;
    vk::ResourceHandle visibility;
    vk::ResourceHandle renderIndices;
    vk::ResourceHandle indirectArguments;
    vk::ResourceHandle bounds;

    [[nodiscard]] bool IsValid() const noexcept
    {
        return instances.IsValid() && visibility.IsValid() && renderIndices.IsValid() && indirectArguments.IsValid() &&
               bounds.IsValid();
    }
};

/// Declares one GPU emitter's simulation and render-export stages in a
/// RenderGraph. BeginFrame arms a one-shot request: a second graph execution
/// in the same engine frame records no particle work, so multiple cameras
/// cannot accidentally advance the simulation more than once. This scheduler
/// and its ParticleGpuRuntime must outlive callbacks stored in the graph.
class ParticleRenderGraph
{
  public:
    ParticleRenderGraph() = default;
    ~ParticleRenderGraph() = default;

    ParticleRenderGraph(const ParticleRenderGraph &) = delete;
    ParticleRenderGraph &operator=(const ParticleRenderGraph &) = delete;
    ParticleRenderGraph(ParticleRenderGraph &&) = delete;
    ParticleRenderGraph &operator=(ParticleRenderGraph &&) = delete;

    [[nodiscard]] bool Attach(vk::RenderGraph &graph, ParticleGpuRuntime &runtime, ParticleGpuBounds &bounds,
                              ParticleGpuGraphSpawnDomain &spawnDomain,
                              ParticleGpuGraphSpawnDomain::GraphResources &spawnResources, uint32_t graphEmitterIndex,
                              const std::string &namePrefix, ParticleGpuMigrator *migration = nullptr,
                              ParticleGpuRibbonTopology *ribbonTopology = nullptr);
    [[nodiscard]] static bool IsFrameRequestValid(const GpuParticleFrameRequest &request) noexcept;
    [[nodiscard]] static bool ShouldUseFusedUpdateRendering(const GpuParticleFrameRequest &request,
                                                            const ParticleGpuRuntime &runtime) noexcept;
    [[nodiscard]] bool CanBeginFrame(const GpuParticleFrameRequest &request) const noexcept;
    [[nodiscard]] bool BeginFrame(const GpuParticleFrameRequest &request) noexcept;
    /// Preserve scheduling when rebuilding around the same resident emitter.
    /// Graph-local pass/resource handles remain those of the new attachment.
    [[nodiscard]] bool PreserveSchedulingFrom(const ParticleRenderGraph &previous) noexcept;
    void Reset() noexcept;
    [[nodiscard]] bool HasCompletedMigration() const noexcept
    {
        return m_migrationCompleted;
    }
    [[nodiscard]] bool ConsumeMigrationCompletion() noexcept;
    [[nodiscard]] GpuParticleContinuationTelemetry ContinuationTelemetry() const noexcept
    {
        return m_runtime ? m_runtime->ContinuationTelemetry() : GpuParticleContinuationTelemetry{};
    }

    [[nodiscard]] bool IsAttached() const noexcept
    {
        return m_runtime != nullptr && m_outputs.IsValid();
    }
    [[nodiscard]] bool HasPendingFrame() const noexcept
    {
        return m_framePending;
    }
    [[nodiscard]] bool HasResetPending() const noexcept
    {
        return m_resetPending;
    }
    [[nodiscard]] bool HasRenderResetPending() const noexcept
    {
        return m_renderResetPending;
    }
    /// Consume the one-shot render reset token. The RenderReset pass uses the
    /// same operation, so an idle frame cannot emit the reset twice.
    [[nodiscard]] bool ConsumeRenderResetPending() noexcept
    {
        if (!m_renderResetPending)
            return false;
        m_renderResetPending = false;
        return true;
    }
    [[nodiscard]] uint64_t LastConsumedFrame() const noexcept
    {
        return m_lastConsumedFrame;
    }
    [[nodiscard]] uint32_t LastConsumedSubstep() const noexcept
    {
        return m_lastConsumedSubstep;
    }
    [[nodiscard]] const GpuParticleGraphOutputs &Outputs() const noexcept
    {
        return m_outputs;
    }
    [[nodiscard]] uint32_t RenderExportPassId() const noexcept
    {
        return m_renderExportPass.id;
    }
    [[nodiscard]] vk::PassHandle RenderExportPass() const noexcept
    {
        return m_renderExportPass;
    }
    [[nodiscard]] vk::PassHandle SimulationTailPass() const noexcept
    {
        return m_simulationTailPass;
    }
    [[nodiscard]] bool IsSimulationPass(uint32_t passId) const noexcept
    {
        return m_firstPass.IsValid() && m_simulationTailPass.IsValid() && passId >= m_firstPass.id &&
               passId <= m_simulationTailPass.id;
    }

  private:
    ParticleGpuRuntime *m_runtime = nullptr;
    ParticleGpuBounds *m_bounds = nullptr;
    ParticleGpuMigrator *m_migrator = nullptr;
    ParticleGpuRibbonTopology *m_ribbonTopology = nullptr;
    ParticleGpuGraphSpawnDomain *m_spawnDomain = nullptr;
    uint32_t m_graphEmitterIndex = 0;
    GpuParticleFrameRequest m_request{};
    GpuParticleGraphOutputs m_outputs{};
    bool m_bootstrapPending = true;
    bool m_contactResetPending = true;
    bool m_migrationPending = false;
    bool m_migrationCompleted = false;
    bool m_framePending = false;
    bool m_resetPending = false;
    bool m_hasConsumedFrame = false;
    uint64_t m_lastConsumedFrame = 0;
    uint32_t m_lastConsumedSubstep = 0;
    vk::PassHandle m_firstPass{};
    vk::PassHandle m_simulationTailPass{};
    vk::PassHandle m_renderExportPass{};
    // RenderReset is needed every rendering frame and once when rendering is
    // disabled, but not for an already-idle non-rendering frame.
    bool m_lastRenderStateActive = false;
    bool m_renderResetPending = true;
};

} // namespace infernux::particle
