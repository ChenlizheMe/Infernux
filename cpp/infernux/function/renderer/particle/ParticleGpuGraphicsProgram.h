#pragma once

#include "ParticleGpuSurfaceBinding.h"
#include <function/renderer/MaterialPassPipeline.h>
#include <function/renderer/rhi/RhiGraphicsPipelinePreparation.h>
#include <function/renderer/shader/DeviceShaderProgram.h>

#include <array>
#include <list>
#include <memory>
#include <optional>
#include <vector>

namespace infernux::particle
{

/// Device publication shared by billboard, mesh and ribbon outputs. Geometry
/// and authored surface keep separate compiled modules and compose actual
/// entries. Per-view bindings remain owned by their camera/light view.
class ParticleGpuGraphicsProgram final
{
  public:
    struct BufferSlot
    {
        uint32_t binding;
        uint8_t source;
    };

    [[nodiscard]] static std::shared_ptr<ParticleGpuGraphicsProgram>
    Create(rhi::Device &device, std::shared_ptr<const ShaderCompilation> geometry,
           std::shared_ptr<const ShaderProgramArtifact> surface, bool softParticles, rhi::CullMode cullMode);
    ~ParticleGpuGraphicsProgram();
    ParticleGpuGraphicsProgram(const ParticleGpuGraphicsProgram &) = delete;
    ParticleGpuGraphicsProgram &operator=(const ParticleGpuGraphicsProgram &) = delete;

    [[nodiscard]] rhi::GraphicsPipelineHandle Get(const MaterialPassPipelineDescriptor &pass,
                                                  const GpuBillboardMaterialState &materialState,
                                                  rhi::BindingLayoutHandle perViewLayout, uint8_t softDepthKind);
    [[nodiscard]] bool Prepare(const MaterialPassPipelineDescriptor &pass,
                               const GpuBillboardMaterialState &materialState,
                               rhi::BindingLayoutHandle perViewLayout, uint8_t softDepthKind,
                               const rhi::GraphicsPipelinePreparer &prepare);

    [[nodiscard]] rhi::BindingLayoutHandle MaterialLayout() const noexcept { return m_materialLayout; }
    [[nodiscard]] rhi::BindingLayoutHandle GeometryLayout(uint8_t kind) const noexcept
    {
        return m_geometryLayouts[kind];
    }
    [[nodiscard]] const std::vector<BufferSlot> &BufferSlots() const noexcept { return m_bufferSlots; }
    [[nodiscard]] std::optional<uint32_t> DepthBinding(uint8_t kind) const noexcept { return m_depthBindings[kind]; }
    [[nodiscard]] bool CanCastShadows() const noexcept;

  private:
    friend class ParticleGpuGraphicsProgramCache;

    ParticleGpuGraphicsProgram(rhi::Device &device, std::shared_ptr<const ShaderCompilation> geometry,
                               std::shared_ptr<const ShaderProgramArtifact> surface, bool softParticles,
                               rhi::CullMode cullMode);
    [[nodiscard]] bool PrepareLayouts();

    struct Pipeline
    {
        MaterialPassPipelineDescriptor pass;
        rhi::BindingLayoutHandle perViewLayout;
        uint8_t state;
        uint8_t softDepthKind;
        std::unique_ptr<DeviceShaderProgram> program;
        rhi::GraphicsPipelineHandle handle;
        rhi::GraphicsPipelinePreparation preparation;
    };

    [[nodiscard]] Pipeline *Acquire(const MaterialPassPipelineDescriptor &pass,
                                    const GpuBillboardMaterialState &materialState,
                                    rhi::BindingLayoutHandle perViewLayout, uint8_t softDepthKind,
                                    const rhi::GraphicsPipelinePreparer *prepare);
    [[nodiscard]] static bool Publish(Pipeline &pipeline);

    rhi::Device &m_device;
    std::shared_ptr<const ShaderCompilation> m_geometry;
    std::shared_ptr<const ShaderProgramArtifact> m_surface;
    const ShaderTargetCode *m_geometryTarget;
    const ShaderTargetCode *m_surfaceTarget;
    rhi::BindingLayoutHandle m_materialLayout;
    std::array<rhi::BindingLayoutHandle, 3> m_geometryLayouts{};
    std::array<std::optional<uint32_t>, 3> m_depthBindings{};
    std::vector<BufferSlot> m_bufferSlots;
    bool m_softParticles;
    rhi::CullMode m_cullMode;
    std::vector<Pipeline> m_pipelines;
};

/// Retains immutable layouts and pass variants across emitter lifetimes.
/// Material values and draw bindings remain in the individual renderer.
class ParticleGpuGraphicsProgramCache final
{
  public:
    explicit ParticleGpuGraphicsProgramCache(rhi::Device &device) : m_device(device) {}
    [[nodiscard]] std::shared_ptr<ParticleGpuGraphicsProgram>
    Acquire(const std::shared_ptr<const ShaderCompilation> &geometry,
            const std::shared_ptr<const ShaderProgramArtifact> &surface, bool softParticles, rhi::CullMode cullMode);

  private:
    rhi::Device &m_device;
    std::list<std::shared_ptr<ParticleGpuGraphicsProgram>> m_recent;
};

} // namespace infernux::particle
