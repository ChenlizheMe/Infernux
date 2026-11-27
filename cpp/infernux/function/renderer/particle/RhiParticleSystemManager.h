#pragma once

#include "ParticleGpuDrawRegistry.h"
#include "ParticleGpuProgramTypes.h"

#include <function/renderer/rhi/RhiCommand.h>
#include <function/renderer/rhi/RhiDevice.h>

#include <cstddef>
#include <cstdint>
#include <memory>
#include <optional>
#include <string>
#include <vector>

namespace infernux
{
class RhiSceneRenderer;
}

namespace infernux::particle
{

/// Backend-neutral RHI GPU particle simulation manager shared across RHI hosts.
/// Owns resident emitter simulation state, `ParticleGpuGraphSpawnDomain`s,
/// `ParticleGpuBounds`, `ParticleGpuMigrator`, `ParticleGpuRibbonTopology`,
/// and `ParticleGpuRenderer` outputs published to `ParticleGpuDrawRegistry`.
class RhiParticleSystemManager final
{
  public:
    RhiParticleSystemManager();
    ~RhiParticleSystemManager();

    RhiParticleSystemManager(const RhiParticleSystemManager &) = delete;
    RhiParticleSystemManager &operator=(const RhiParticleSystemManager &) = delete;

    [[nodiscard]] bool Initialize(rhi::Device &device, ParticleGpuDrawRegistry &drawRegistry,
                                  RhiSceneRenderer *scene = nullptr, GpuBillboardTextureResolver textureResolver = {},
                                  GpuParticleVectorFieldTextureResolver vectorFieldResolver = {},
                                  GpuParticleSkinnedMeshResolver skinnedMeshResolver = {});
    void Shutdown() noexcept;

    [[nodiscard]] GpuParticlePublicationStatus ApplyGraph(const GpuParticleGraphProgram &program,
                                                          std::string *error = nullptr);
    [[nodiscard]] GpuParticlePublicationStatus ApplyGraphs(const std::vector<GpuParticleGraphProgram> &programs,
                                                           std::string *error = nullptr);
    [[nodiscard]] bool UpdateGraphParameters(uint64_t graphInstanceId,
                                             const std::vector<GpuParticleParameterUpdate> &updates,
                                             std::string *error = nullptr);

    [[nodiscard]] uint64_t CurrentScheduleFrameIndex() const noexcept;
    [[nodiscard]] bool BeginFrameBatch(uint64_t graphInstanceId, const std::vector<GpuParticleBatchFrameItem> &items);
    [[nodiscard]] bool SetEmitterPlaying(uint64_t id, bool playing);
    [[nodiscard]] bool Reset(uint64_t id);
    void ResetAll();
    void Clear();

    [[nodiscard]] bool HasPendingGpuWork() const noexcept;
    [[nodiscard]] bool RecordSimulation(const rhi::CommandEncoder &encoder);
    void NotifySubmission(bool submitted = true) noexcept;

    [[nodiscard]] bool RequiresSceneDepth(uint32_t cameraMask, int32_t queueMin, int32_t queueMax) const noexcept;
    [[nodiscard]] bool WasEmitterExportedThisFrame(uint64_t emitterId) const noexcept;
    void ReleaseView(rhi::BufferHandle globals) noexcept;

    [[nodiscard]] uint64_t ActiveArtifactRevision(uint64_t id) const noexcept;
    [[nodiscard]] bool ActiveStateWasPreserved(uint64_t id) const noexcept;
    [[nodiscard]] size_t ActiveOutputCount(uint64_t id) const noexcept;
    [[nodiscard]] int32_t ActiveOutputRenderQueue(uint64_t emitterId, uint64_t outputId) const noexcept;
    [[nodiscard]] std::optional<ParticleOutputSemantics> ActiveOutputSemantics(uint64_t emitterId,
                                                                               uint64_t outputId) const noexcept;
    [[nodiscard]] const std::string &LastError() const noexcept;

  private:
    struct Impl;
    std::unique_ptr<Impl> m_impl;
};

} // namespace infernux::particle
