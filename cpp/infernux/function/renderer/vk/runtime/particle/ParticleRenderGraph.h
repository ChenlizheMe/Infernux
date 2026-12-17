#pragma once

#include <function/renderer/particle/ParticleGpuBounds.h>
#include <function/renderer/particle/ParticleGpuCuller.h>
#include <function/renderer/particle/ParticleGpuGraphicsProgram.h>
#include <function/renderer/particle/ParticleGpuMigrator.h>
#include <function/renderer/particle/ParticleGpuProgramTypes.h>
#include <function/renderer/particle/ParticleGpuRibbonTopology.h>
#include <function/renderer/particle/ParticleGpuRuntime.h>
#include <function/renderer/particle/ParticleGpuSorter.h>
#include <function/renderer/particle/ParticleGpuSpawnDomain.h>

#include <function/renderer/RenderGraphIdentity.h>

#include <cstddef>
#include <cstdint>
#include <memory>
#include <string>
#include <string_view>
#include <vector>

namespace infernux
{
class GpuRetirementQueue;
namespace vk
{
class VkDeviceContext;
class VkPipelineManager;
class VkResourceManager;
} // namespace vk
} // namespace infernux

namespace infernux::particle
{

/// Resource versions belong to one RenderGraph construction, independently
/// of the resident GPU domain shared by old and replacement graphs.
struct ParticleSpawnGraphResources
{
    GraphResourceHandle burstRequests;
    GraphResourceHandle consuming;
    GraphResourceHandle metadata;
    GraphResourceHandle parameters;
    GraphResourceHandle playingRequests;
    GraphResourceHandle playingStates;

    [[nodiscard]] bool IsValid() const noexcept;
    template <typename Builder> void DeclarePrepare(Builder &builder);
    template <typename Builder> void DeclareKernelWrite(Builder &builder);
    template <typename Builder> void DeclareExportRead(Builder &builder);
    template <typename Builder> void DeclareInitRead(Builder &builder);
};

template <typename Graph>
[[nodiscard]] bool AttachParticleSpawnDomain(ParticleGpuGraphSpawnDomain &domain, Graph &graph,
                                             const std::string &namePrefix, ParticleSpawnGraphResources &resources);

class ParticleGpuDrawRegistry;
class ParticleGpuSystemManager;

[[nodiscard]] bool InitializeVulkanParticleGpuSystemManager(
    ParticleGpuSystemManager &manager, vk::VkDeviceContext &context, vk::VkPipelineManager &pipelines,
    vk::VkResourceManager &resources, GpuRetirementQueue &deletionQueue, ParticleGpuDrawRegistry &drawRegistry,
    GpuBillboardTextureResolver textureResolver = {},
    GpuParticleVectorFieldTextureResolver vectorFieldTextureResolver = {},
    GpuParticleSkinnedMeshResolver skinnedMeshResolver = {}, const GpuParticleSortProgram &sortProgram = {},
    const GpuParticleCullProgram &cullProgram = {}, const GpuParticleBoundsProgram &boundsProgram = {},
    const GpuParticleMigrationProgram &migrationProgram = {}, const GpuParticleSpawnProgram &spawnProgram = {},
    const GpuParticleRibbonProgram &ribbonTopologyProgram = {}, CompiledParticleShader stateGatherShader = {},
    const GpuParticleGraphicsPrograms &graphicsPrograms = {});

struct GpuParticleGraphOutputs
{
    GraphResourceHandle instances;
    GraphResourceHandle visibility;
    GraphResourceHandle renderIndices;
    GraphResourceHandle indirectArguments;
    GraphResourceHandle bounds;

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
    ParticleRenderGraph();
    ~ParticleRenderGraph();

    ParticleRenderGraph(const ParticleRenderGraph &) = delete;
    ParticleRenderGraph &operator=(const ParticleRenderGraph &) = delete;
    ParticleRenderGraph(ParticleRenderGraph &&) = delete;
    ParticleRenderGraph &operator=(ParticleRenderGraph &&) = delete;

    template <typename Graph>
    [[nodiscard]] bool AttachSimulation(Graph &graph, ParticleGpuRuntime &runtime, ParticleGpuBounds &bounds,
                                        ParticleGpuGraphSpawnDomain &spawnDomain,
                                        ParticleSpawnGraphResources &spawnResources, uint32_t graphEmitterIndex,
                                        const std::string &namePrefix, ParticleGpuMigrator *migration = nullptr,
                                        ParticleGpuRibbonTopology *ribbonTopology = nullptr);
    template <typename Graph>
    [[nodiscard]] bool AttachRenderExport(Graph &graph, ParticleSpawnGraphResources &spawnResources,
                                          const std::string &namePrefix, bool setSubmissionBoundary = true);
    template <typename Graph>
    [[nodiscard]] bool Attach(Graph &graph, ParticleGpuRuntime &runtime, ParticleGpuBounds &bounds,
                              ParticleGpuGraphSpawnDomain &spawnDomain,
                              ParticleSpawnGraphResources &spawnResources, uint32_t graphEmitterIndex,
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
    [[nodiscard]] GraphPassHandle RenderExportPass() const noexcept
    {
        return m_renderExportPass;
    }
    [[nodiscard]] GraphPassHandle SimulationTailPass() const noexcept
    {
        return m_simulationTailPass;
    }
    [[nodiscard]] bool IsSimulationPass(uint32_t passId) const noexcept
    {
        return m_firstPass.IsValid() && m_simulationTailPass.IsValid() && passId >= m_firstPass.id &&
               passId <= m_simulationTailPass.id;
    }

  private:
    struct PendingAttachment;
    ParticleGpuRuntime *m_runtime = nullptr;
    ParticleGpuBounds *m_bounds = nullptr;
    ParticleGpuMigrator *m_migrator = nullptr;
    ParticleGpuRibbonTopology *m_ribbonTopology = nullptr;
    ParticleGpuGraphSpawnDomain *m_spawnDomain = nullptr;
    std::unique_ptr<PendingAttachment> m_pendingAttachment;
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
    GraphPassHandle m_firstPass{};
    GraphPassHandle m_simulationTailPass{};
    GraphPassHandle m_renderExportPass{};
    // RenderReset is needed every rendering frame and once when rendering is
    // disabled, but not for an already-idle non-rendering frame.
    bool m_lastRenderStateActive = false;
    bool m_renderResetPending = true;
};

} // namespace infernux::particle
