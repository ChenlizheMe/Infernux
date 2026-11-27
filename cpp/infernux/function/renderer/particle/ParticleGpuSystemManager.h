#pragma once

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
#include "ParticleRenderGraph.h"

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
#include <vulkan/vulkan.h>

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
namespace vk
{
class VkDeviceContext;
class VkPipelineManager;
class VkResourceManager;
class VulkanFrameSubmission;
} // namespace vk

namespace particle
{

class ParticleGpuDrawRegistry;

/// Owns all GPU particle emitters and their once-per-engine-frame simulation
/// graph. Camera graphs consume only the exported instance/indirect buffers.
class ParticleGpuSystemManager
{
  public:
    ParticleGpuSystemManager();
    ~ParticleGpuSystemManager();

    ParticleGpuSystemManager(const ParticleGpuSystemManager &) = delete;
    ParticleGpuSystemManager &operator=(const ParticleGpuSystemManager &) = delete;
    ParticleGpuSystemManager(ParticleGpuSystemManager &&) = delete;
    ParticleGpuSystemManager &operator=(ParticleGpuSystemManager &&) = delete;

    [[nodiscard]] bool
    Initialize(vk::VkDeviceContext &context, vk::VkPipelineManager &pipelines, vk::VkResourceManager &resources,
               GpuRetirementQueue &deletionQueue, ParticleGpuDrawRegistry &drawRegistry,
               GpuBillboardTextureResolver textureResolver = {},
               GpuParticleVectorFieldTextureResolver vectorFieldTextureResolver = {},
               GpuParticleSkinnedMeshResolver skinnedMeshResolver = {}, const GpuParticleSortProgram &sortProgram = {},
               const GpuParticleCullProgram &cullProgram = {}, const GpuParticleBoundsProgram &boundsProgram = {},
               const GpuParticleMigrationProgram &migrationProgram = {},
               const GpuParticleSpawnProgram &spawnProgram = {},
               const GpuParticleRibbonProgram &ribbonTopologyProgram = {},
               CompiledParticleShader stateGatherShader = {}, const GpuParticleGraphicsPrograms &graphicsPrograms = {});
    void Shutdown() noexcept;
    [[nodiscard]] bool PrepareOutputPipeline(const GpuParticleOutputProgram &output,
                                             const MaterialPassPipelineDescriptor &pass,
                                             rhi::BindingLayoutHandle viewLayout, bool sceneDepthIsDepth);

    /// Compile then publish one complete graph transaction. The active graph
    /// remains untouched when any runtime, renderer, or RenderGraph
    /// compilation step fails or an original resource upload is still pending.
    [[nodiscard]] GpuParticlePublicationStatus ApplyGraph(const GpuParticleGraphProgram &program,
                                                          std::string *error = nullptr);
    /// Compile and publish several independent graph instances as one
    /// transaction. Scene activation uses this path so N ParticleSystem
    /// components do not rebuild the shared GPU graph N times.
    [[nodiscard]] GpuParticlePublicationStatus ApplyGraphs(const std::vector<GpuParticleGraphProgram> &programs,
                                                           std::string *error = nullptr);
    void RegisterMeshUploadWork(FrameWorkOwner &owner);
    /// Update graph-instance parameters in place. No shader, pipeline, or
    /// particle-state resource is rebuilt.
    [[nodiscard]] bool UpdateGraphParameters(uint64_t graphInstanceId,
                                             const std::vector<GpuParticleParameterUpdate> &updates,
                                             std::string *error = nullptr);
    /// Publish a scene-owned collider snapshot. No GPU work is recorded until
    /// the next particle simulation boundary.
    void NotifySubmission(bool submitted) noexcept;
    [[nodiscard]] bool PublishCollisionScene(const GpuParticleCollisionSceneSnapshot &snapshot,
                                             std::string *error = nullptr);
    [[nodiscard]] uint64_t CollisionSceneRevision() const noexcept;
    [[nodiscard]] uint32_t CollisionSceneColliderCount() const noexcept;
    /// True when at least one resident emitter has compiled collision work.
    /// Scene extraction uses this to avoid rebuilding collider snapshots for
    /// particle graphs that cannot consume them.
    [[nodiscard]] bool RequiresCollisionScene() const noexcept;
    /// Replace only render resources that reference this live material. The
    /// simulation runtime and all surviving particles remain untouched.
    [[nodiscard]] bool RefreshMaterialProgram(const std::shared_ptr<InxMaterial> &material,
                                              std::shared_ptr<const ShaderProgramArtifact> shaderProgram,
                                              std::string *error = nullptr);
    /// Notify resident output materials even when a failed texture has never
    /// published a GPU slot and the output uses a transient material instance.
    void InvalidateTextureAssets(const std::string &textureGuid);
    void Clear();

    [[nodiscard]] bool BeginFrame(uint64_t id, const GpuParticleFrameRequest &request,
                                  const GpuParticleTransforms &transforms);
    /// Atomically arms all GPU emitters belonging to one ParticleGraph
    /// instance. No scheduler is armed until the complete batch validates and
    /// all transform uploads succeed.
    [[nodiscard]] bool BeginFrameBatch(uint64_t graphInstanceId, const std::vector<GpuParticleBatchFrameItem> &items);
    /// Update one emitter's graph-owned runtime playing state without rebuilding resources.
    [[nodiscard]] bool SetEmitterPlaying(uint64_t id, bool playing);
    [[nodiscard]] bool Reset(uint64_t id);
    /// Arm bootstrap on every resident emitter. Play/Stop must not resume
    /// indirect dispatches from a previous generation's alive list.
    void ResetAll();
    void Execute(VkCommandBuffer commandBuffer);
    /// Drop a half-open async simulation/export recording after Play/Stop.
    /// The next submission must begin a new compiled batch session.
    void AbortAsyncRecording() noexcept;
    /// Record the pre-export simulation phase on an independent Compute queue.
    [[nodiscard]] bool RecordAsyncSimulation(VkCommandBuffer commandBuffer);
    /// Record Rendering/Bounds after the current Graphics frame has consumed
    /// the previous exported particle output.
    [[nodiscard]] bool RecordAsyncExport(VkCommandBuffer commandBuffer);
    /// True when the compiled graph can record simulation and export as two
    /// Compute submissions. Preroll and offscreen policy still allow this;
    /// they only forbid overlapping simulation with the current Graphics frame.
    [[nodiscard]] bool CanRecordPartitioned() const noexcept;
    [[nodiscard]] bool CanExecuteAsync() const noexcept;
    /// Returns true only when the frame compute callback would record useful
    /// particle work (simulation, collision upload, or diagnostics).
    [[nodiscard]] bool HasPendingGpuWork() const noexcept;
    /// Changes whenever a simulation graph is published. Frame scheduling
    /// uses this to synchronously prime newly exported render data once.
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
    /// Arm one counter-and-bounds snapshot. Collision counters are sampled by
    /// the next update and accumulate only across diagnostic sample frames for
    /// the current resident state. No transfer or readback resource exists
    /// until this method is called, and completion never stalls the renderer.
    [[nodiscard]] uint64_t RequestDiagnostics(uint64_t graphInstanceId, uint32_t sampleFrames = 60,
                                              uint32_t stateSampleCount = 0);
    [[nodiscard]] GpuParticleDiagnosticSnapshot QueryDiagnostics(uint64_t requestId) const;
    [[nodiscard]] std::vector<std::shared_ptr<GpuParticleStatePort>>
    CaptureState(uint64_t graphInstanceId, uint64_t emitterId, uint64_t artifactRevision, uint32_t firstRow,
                 uint32_t rowCount, std::vector<GpuParticleStateField> fields);
    void PrepareStateCaptures(vk::VulkanFrameSubmission &frame, rhi::ComputeHost &host, FrameWorkOwner &owner);

  private:
    struct Impl;
    std::unique_ptr<Impl> m_impl;
};

} // namespace particle
} // namespace infernux
