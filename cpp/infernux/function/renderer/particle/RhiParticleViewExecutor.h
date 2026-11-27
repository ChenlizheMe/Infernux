#pragma once

#include "ParticleGpuDrawRegistry.h"

#include <function/renderer/MaterialPassPipeline.h>
#include <function/renderer/rhi/RhiCommand.h>
#include <function/renderer/rhi/RhiDevice.h>
#include <function/renderer/shader/ShaderViewBindings.h>

#include <cstdint>
#include <memory>

namespace infernux
{
struct RenderViewData;
}

namespace infernux::particle
{

class RhiParticleSystemManager;

/// Per-camera-view RHI GPU particle culler, depth sorter, and draw executor.
/// Consumes `ParticleGpuDrawRegistry` entries without mutating simulation-owned
/// buffers, keeping independent frustum-culled and radix-sorted index streams per view.
class RhiParticleViewExecutor final
{
  public:
    RhiParticleViewExecutor(rhi::Device &device, const ParticleGpuDrawRegistry &registry,
                            const RhiParticleSystemManager *manager = nullptr);
    ~RhiParticleViewExecutor();

    RhiParticleViewExecutor(const RhiParticleViewExecutor &) = delete;
    RhiParticleViewExecutor &operator=(const RhiParticleViewExecutor &) = delete;

    void RecordPreparation(const rhi::CommandEncoder &encoder, const RenderViewData &view);

    [[nodiscard]] bool RecordDraw(const rhi::GraphicsCommandEncoder &encoder, const RenderViewData &view,
                                  const ShaderViewBindings &bindings, const MaterialPassPipelineDescriptor &target,
                                  int32_t queueMin, int32_t queueMax, bool hasPreviousViewSample = true,
                                  rhi::TextureViewHandle sceneDepth = {}, bool sceneDepthIsDepth = true);

    void Clear() noexcept;

  private:
    struct Impl;
    std::unique_ptr<Impl> m_impl;
};

} // namespace infernux::particle
