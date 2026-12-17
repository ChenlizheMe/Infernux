#pragma once

#include "../host/RendererBackendHost.h"
#include "ParticleGpuBounds.h"
#include "ParticleGpuCollisionScene.h"
#include "ParticleGpuCuller.h"
#include "ParticleGpuMigrator.h"
#include "ParticleGpuOutputRenderer.h"
#include "ParticleGpuProgramTypes.h"
#include "ParticleGpuPublicationStatus.h"
#include "ParticleGpuRibbonTopology.h"
#include "ParticleGpuSorter.h"
#include "ParticleGpuSurfaceBinding.h"
#include "ParticleOutputSemantics.h"

#include <core/types/ShaderProgramArtifact.h>
#include <function/resources/InxTexture/InxTexture.h>
#include <function/scene/ObjectHandle.h>

#include <array>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <limits>
#include <memory>
#include <optional>
#include <string>
#include <string_view>
#include <vector>

#include <glm/glm.hpp>

namespace infernux
{

class GpuRetirementQueue;
class FrameWorkOwner;
class InxSkinnedMesh;
class InxMesh;
namespace rhi
{
class ComputeBuffer;
class ComputeHost;
} // namespace rhi

namespace particle
{

class ParticleGpuDrawRegistry;
struct ParticleGpuSystemManagerBackendAccess;

class ParticleGpuSystemManager
{
    friend struct ParticleGpuSystemManagerBackendAccess;

  public:
    ParticleGpuSystemManager();
    ~ParticleGpuSystemManager();

    ParticleGpuSystemManager(const ParticleGpuSystemManager &) = delete;
    ParticleGpuSystemManager &operator=(const ParticleGpuSystemManager &) = delete;
    ParticleGpuSystemManager(ParticleGpuSystemManager &&) = delete;
    ParticleGpuSystemManager &operator=(ParticleGpuSystemManager &&) = delete;

    void Shutdown() noexcept;
    [[nodiscard]] bool PrepareOutputPipeline(const GpuParticleOutputProgram &output,
                                             const MaterialPassPipelineDescriptor &pass,
                                             rhi::BindingLayoutHandle viewLayout, bool sceneDepthIsDepth);

    [[nodiscard]] GpuParticlePublicationStatus ApplyGraph(const GpuParticleGraphProgram &program,
                                                          std::string *error = nullptr, bool waitForCompute = false);
    [[nodiscard]] GpuParticlePublicationStatus ApplyGraphs(const std::vector<GpuParticleGraphProgram> &programs,
                                                           std::string *error = nullptr, bool waitForCompute = false);
    void RegisterMeshUploadWork(FrameWorkOwner &owner);
    [[nodiscard]] bool UpdateGraphParameters(uint64_t graphInstanceId,
                                             const std::vector<GpuParticleParameterUpdate> &updates,
                                             std::string *error = nullptr);
    void NotifySubmission(bool submitted) noexcept;
    [[nodiscard]] bool PublishCollisionScene(const GpuParticleCollisionSceneSnapshot &snapshot,
                                             std::string *error = nullptr);
    [[nodiscard]] uint64_t CollisionSceneRevision() const noexcept;
    [[nodiscard]] uint32_t CollisionSceneColliderCount() const noexcept;
    [[nodiscard]] bool RequiresCollisionScene() const noexcept;
    [[nodiscard]] bool RefreshMaterialProgram(const std::shared_ptr<InxMaterial> &material,
                                              std::shared_ptr<const ShaderProgramArtifact> shaderProgram,
                                              std::string *error = nullptr);
    void InvalidateTextureAssets(const std::string &textureGuid);
    void Clear();

    [[nodiscard]] bool BeginFrame(uint64_t id, const GpuParticleFrameRequest &request,
                                  const GpuParticleTransforms &transforms);
    [[nodiscard]] bool BeginFrameBatch(uint64_t graphInstanceId, const std::vector<GpuParticleBatchFrameItem> &items);
    [[nodiscard]] bool SetEmitterPlaying(uint64_t id, bool playing);
    [[nodiscard]] bool Reset(uint64_t id);
    void ResetAll();
    void Execute(rhi::CommandRecordingHandle command);
    void AbortAsyncRecording() noexcept;
    [[nodiscard]] bool RecordAsyncSimulation(rhi::CommandRecordingHandle command);
    [[nodiscard]] bool RecordAsyncExport(rhi::CommandRecordingHandle command);
    [[nodiscard]] bool CanRecordPartitioned() const noexcept;
    [[nodiscard]] bool CanExecuteAsync() const noexcept;
    [[nodiscard]] bool HasPendingGpuWork() const noexcept;
    [[nodiscard]] uint64_t AsyncExecutionGeneration() const noexcept;

    [[nodiscard]] bool Contains(uint64_t id) const;
    [[nodiscard]] size_t Size() const;
    [[nodiscard]] GpuParticleTelemetrySnapshot TelemetrySnapshot() const;
    [[nodiscard]] uint64_t ActiveArtifactRevision(uint64_t id) const;
    [[nodiscard]] bool ActiveStateWasPreserved(uint64_t id) const;
    [[nodiscard]] size_t ActiveOutputCount(uint64_t id) const;
    [[nodiscard]] uint64_t ActiveVectorFieldGeneration(uint64_t id, uint32_t interfaceIndex) const;
    [[nodiscard]] int32_t ActiveOutputRenderQueue(uint64_t emitterId, uint64_t outputId) const;
    [[nodiscard]] std::optional<ParticleOutputSemantics> ActiveOutputSemantics(uint64_t emitterId,
                                                                               uint64_t outputId) const;
    [[nodiscard]] uint64_t RequestDiagnostics(uint64_t graphInstanceId, uint32_t sampleFrames = 60,
                                              uint32_t stateSampleCount = 0);
    [[nodiscard]] GpuParticleDiagnosticSnapshot QueryDiagnostics(uint64_t requestId) const;
    [[nodiscard]] std::vector<std::shared_ptr<GpuParticleStatePort>>
    CaptureState(uint64_t graphInstanceId, uint64_t emitterId, uint64_t artifactRevision, uint32_t firstRow,
                 uint32_t rowCount, std::vector<GpuParticleStateField> fields);
    void PrepareStateCaptures(rhi::FrameSubmissionHost &frame, rhi::ComputeHost &host, FrameWorkOwner &owner);

  private:
    struct Impl;
    std::unique_ptr<Impl> m_impl;
};

} // namespace particle
} // namespace infernux

